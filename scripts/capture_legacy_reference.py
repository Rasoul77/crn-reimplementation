"""Capture one nuScenes mini example using the original CRN checkout."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
from unittest.mock import patch


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", required=True, type=Path)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--sample-index", type=int,
                        help="Default: first mini_val sample with full keyframe history.")
    args = parser.parse_args()
    for name in ("legacy_root", "data_root", "checkpoint", "output", "baseline_dir"):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    return args


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select_sample_index(dataset, requested_index):
    if requested_index is not None:
        if not 0 <= requested_index < len(dataset):
            raise SystemExit(f"Sample index must be in [0, {len(dataset) - 1}].")
        return requested_index

    for index in range(-min(dataset.key_idxes), len(dataset)):
        scene = dataset.infos[index]["scene_token"]
        if all(dataset.infos[index + offset]["scene_token"] == scene
               for offset in dataset.key_idxes):
            return index
    raise SystemExit("No mini_val sample has the full keyframe history. Use --sample-index "
                     "to capture a sample with the legacy scene-boundary padding.")


def to_cpu(value):
    if isinstance(value, dict):
        return {key: to_cpu(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [to_cpu(item) for item in value]
    if value is None:
        return None
    return value.detach().cpu().clone()


def capture(torch, model, images, matrices, radar, image_meta, use_amp):
    from layers.backbones import rvt_lss_fpn

    outputs = {}

    def record(name, select):
        def hook(_module, _inputs, result):
            outputs.setdefault(name, []).append(to_cpu(select(result)))
        return hook

    targets = [
        ("radar_voxelization", model.backbone_pts.pts_voxel_layer, lambda x: x),
        ("radar_voxel_features", model.backbone_pts.pts_voxel_encoder, lambda x: x),
        ("radar_context_occupancy", model.backbone_pts, lambda x: x[:2]),
        ("camera_pyramid", model.backbone_img.img_neck, lambda x: x),
        ("camera_depth_context", model.backbone_img.depth_net, lambda x: x),
        ("camera_radar_bev", model.backbone_img, lambda x: x[0]),
        ("fused_bev", model.fuser, lambda x: x[0]),
        ("head_outputs", model.head, lambda x: x[0]),
    ]
    for index, layer in enumerate(model.fuser.attn_layers):
        targets.append((f"cross_attention_{index}", layer, lambda x: x))
    hooks = [module.register_forward_hook(record(name, select))
             for name, module, select in targets]
    legacy_geometry = model.backbone_img.get_geometry_collapsed

    def geometry_with_half_bda(sensor2ego, intrinsics, ida, bda):
        # The legacy implementation explicitly casts its points to half before
        # the BDA matmul. Autocast usually matches the BDA operand to that dtype.
        return legacy_geometry(sensor2ego, intrinsics, ida,
                               bda.half() if bda is not None else None)

    geometry_context = nullcontext() if use_amp else patch.object(
        model.backbone_img, "get_geometry_collapsed", geometry_with_half_bda
    )
    legacy_pool = rvt_lss_fpn.average_voxel_pooling

    def capture_pool(coordinates, features, positions, grid_size):
        pooled, counts = legacy_pool(coordinates, features, positions, grid_size)
        outputs.setdefault("bev_pool_xy", []).append(to_cpu(coordinates[..., :2].squeeze(-3)))
        outputs.setdefault("bev_pool_counts", []).append(to_cpu(counts))
        return pooled, counts

    try:
        with torch.no_grad(), torch.cuda.amp.autocast(enabled=use_amp), geometry_context, \
                patch.object(rvt_lss_fpn, "average_voxel_pooling", capture_pool):
            predictions = model(images, matrices, sweep_ptss=radar)
            boxes, scores, labels = model.get_bboxes(predictions, image_meta)[0]
            outputs["detections"] = to_cpu({
                "boxes": boxes.tensor, "scores": scores, "labels": labels,
            })
        torch.cuda.synchronize()
    finally:
        for hook in hooks:
            hook.remove()
    return outputs


def baseline_details(directory, token):
    metrics_path = directory / "metrics_summary.json"
    results_path = directory / "results_nusc.json"
    metrics = json.loads(metrics_path.read_text())
    predictions = json.loads(results_path.read_text())["results"]
    return {
        "sample_count": len(predictions),
        "selected_sample_detection_count": len(predictions[token]),
        "mean_ap": metrics["mean_ap"],
        "nd_score": metrics["nd_score"],
        "metrics_sha256": sha256(metrics_path),
        "predictions_sha256": sha256(results_path),
    }


def main():
    args = parse_args()
    experiment = args.legacy_root / "exps/det/CRN_r18_256x704_128x128_4key.py"
    split_metadata = args.data_root / "nuscenes_infos_mini_val.pkl"
    for path in (experiment, split_metadata, args.checkpoint):
        if not path.is_file():
            raise SystemExit(f"Required file not found: {path}")

    sys.path.insert(0, str(args.legacy_root))
    sys.path.insert(1, str(args.legacy_root / "mmdetection3d"))
    os.chdir(args.legacy_root)
    os.environ.setdefault("NUMBA_CACHE_DIR", tempfile.gettempdir())

    import torch
    import torchvision
    from mmcv.cnn.utils.weight_init import PretrainedInit
    from pytorch_lightning import seed_everything
    from exps.det.CRN_r18_256x704_128x128_4key import CRNLightningModel

    if not torch.cuda.is_available():
        raise SystemExit("Legacy CRN reference capture requires a CUDA device.")
    seed_everything(0)
    torch.backends.cudnn.benchmark = False
    default_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    default_cudnn_tf32 = torch.backends.cudnn.allow_tf32

    with tempfile.TemporaryDirectory(prefix="crn-legacy-") as run_dir:
        # The complete checkpoint restores these weights immediately after construction.
        with patch.object(PretrainedInit, "__call__", lambda _initializer, _module: None):
            runner = CRNLightningModel(batch_size_per_device=1, data_root=str(args.data_root),
                                       default_root_dir=run_dir)
        runner.val_info_paths = str(split_metadata)
        # PyTorch 1.9 uses pickle here. Use the trusted CRN release checkpoint.
        checkpoint = torch.load(str(args.checkpoint), map_location="cpu")
        runner.load_state_dict(checkpoint["state_dict"], strict=True)
        loader = runner.val_dataloader()
        sample_index = select_sample_index(loader.dataset, args.sample_index)
        sample = loader.dataset[sample_index]
        batch = loader.collate_fn([sample])

    images, matrices, image_meta, _, _, _, _, radar = batch
    token = image_meta[0]["token"]
    tensor_inputs = {"images": images, "matrices": matrices, "radar": radar}

    baseline = None
    if args.baseline_dir is not None:
        baseline = baseline_details(args.baseline_dir, token)
    manifest = {
        "schema_version": 2,
        "sample_index": sample_index,
        "sample_token": token,
        "split": "mini_val",
        "checkpoint_sha256": sha256(args.checkpoint),
        "split_metadata_sha256": sha256(split_metadata),
        "legacy_git_revision": subprocess.check_output(
            ["git", "-C", str(args.legacy_root), "rev-parse", "HEAD"], text=True
        ).strip(),
        "legacy_experiment_sha256": sha256(experiment),
        "camera_names": loader.dataset.ida_aug_conf["cams"],
        "camera_timestamps": sample[6].tolist(),
        "ego2global_rotation": image_meta[0]["ego2global_rotation"].tolist(),
        "ego2global_translation": image_meta[0]["ego2global_translation"].tolist(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "torchvision": str(torchvision.__version__),
        "cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(),
        "seed": 0,
        "saved_mini_baseline": baseline,
    }

    model = runner.model.eval().cuda()
    cuda_images = images.cuda()
    cuda_matrices = {name: matrix.cuda() for name, matrix in matrices.items()}
    cuda_radar = radar.cuda()
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".capture-", dir=args.output.parent) as temp:
        output = Path(temp)
        torch.save(tensor_inputs, output / "inputs.pt")
        manifest["capture"] = {}
        for precision, use_amp in (("fp32", False), ("amp_fp16", True)):
            torch.backends.cuda.matmul.allow_tf32 = use_amp and default_matmul_tf32
            torch.backends.cudnn.allow_tf32 = use_amp and default_cudnn_tf32
            outputs = capture(torch, model, cuda_images, cuda_matrices, cuda_radar,
                              image_meta, use_amp)
            torch.save(outputs, output / f"{precision}.pt")
            manifest["capture"][precision] = {
                "detection_count": len(outputs["detections"]["scores"]),
                "output_groups": list(outputs),
                "matmul_tf32": torch.backends.cuda.matmul.allow_tf32,
                "cudnn_tf32": torch.backends.cudnn.allow_tf32,
                "explicit_half_bda_cast": not use_amp,
            }
            del outputs
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        output.rename(args.output)
    print(f"Captured {token} in {args.output}")


if __name__ == "__main__":
    main()
