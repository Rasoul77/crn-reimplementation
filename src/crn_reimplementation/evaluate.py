"""Run standalone CRN-R18 evaluation on the official nuScenes mini validation split."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import numpy as np
from pyquaternion import Quaternion
import torch
from torch.utils.data import DataLoader
import torchvision

from .data import NuScenesMiniDataset
from .detection import CLASS_NAMES
from .model import R18Detector


MODALITY = {
    "use_lidar": False, "use_camera": True, "use_radar": True,
    "use_map": False, "use_external": False,
}
DEFAULT_ATTRIBUTES = {
    "car": "vehicle.parked", "truck": "vehicle.parked",
    "construction_vehicle": "vehicle.parked", "bus": "vehicle.moving", "trailer": "vehicle.parked",
    "barrier": "", "motorcycle": "cycle.without_rider", "bicycle": "cycle.without_rider",
    "pedestrian": "pedestrian.moving", "traffic_cone": "",
}
VEHICLES = frozenset(("car", "truck", "construction_vehicle", "bus", "trailer"))
CYCLES = frozenset(("bicycle", "motorcycle"))
MATCH_DISTANCE_METERS = 0.5


def _attribute(name, speed):
    if speed > 0.2:
        if name in VEHICLES:
            return "vehicle.moving"
        if name in CYCLES:
            return "cycle.with_rider"
    else:
        if name == "pedestrian":
            return "pedestrian.standing"
        if name == "bus":
            return "vehicle.stopped"
    return DEFAULT_ATTRIBUTES[name]


def format_predictions(prediction, token, rotation, translation, max_boxes):
    """Transform ego-frame predictions using the original CRN export convention."""
    from nuscenes.utils.data_classes import Box

    boxes = prediction["boxes"].detach().cpu().numpy()
    scores = prediction["scores"].detach().cpu().numpy()
    labels = prediction["labels"].detach().cpu().numpy()
    indices = scores.argsort()[::-1][:max_boxes]
    ego_to_global = Quaternion(rotation)
    annotations = []
    for index in indices:
        x, y, z, length, width, height, yaw, vx, vy = boxes[index]
        name = CLASS_NAMES[labels[index]]
        # CRN passes the decoded bottom z through to the submission unchanged.
        box = Box(
            [x, y, z], [width, length, height],
            Quaternion(axis=[0, 0, 1], radians=yaw), velocity=[vx, vy, 0.0],
        )
        box.rotate(ego_to_global)
        box.translate(translation)
        annotations.append({
            "sample_token": token,
            "translation": box.center.tolist(),
            "size": box.wlh.tolist(),
            "rotation": box.orientation.elements.tolist(),
            "velocity": list(box.velocity[:2]),
            "detection_name": name,
            "detection_score": float(scores[index]),
            "attribute_name": _attribute(name, float(np.hypot(*box.velocity[:2]))),
        })
    return annotations


def _sample_matches(predictions, baseline):
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    matched_distance = []
    for name in CLASS_NAMES:
        current_xy = [box["translation"][:2] for box in predictions if box["detection_name"] == name]
        baseline_xy = [box["translation"][:2] for box in baseline if box["detection_name"] == name]
        if not current_xy or not baseline_xy:
            continue
        distances = cdist(current_xy, baseline_xy)
        valid = distances < MATCH_DISTANCE_METERS
        # Make an unmatched pair cost more than all possible in-range edges.
        penalty = (min(distances.shape) + 1) * MATCH_DISTANCE_METERS
        rows, cols = linear_sum_assignment(np.where(valid, distances, penalty))
        matched_distance.extend(distances[rows, cols][valid[rows, cols]].tolist())
    return {
        "predictions": len(predictions),
        "baseline_predictions": len(baseline),
        "matched": len(matched_distance),
        "mean_center_distance_m": float(np.mean(matched_distance)) if matched_distance else None,
    }


def compare_to_baseline(predictions, metrics, baseline, baseline_metrics):
    """Compare exported detections by class and ground-plane center."""
    if predictions.keys() != baseline.keys():
        raise ValueError("The baseline must contain the same mini validation sample tokens")
    samples = {token: _sample_matches(boxes, baseline[token]) for token, boxes in predictions.items()}
    return {
        "match_distance_m": MATCH_DISTANCE_METERS,
        "matching_uses_class_and_xy_center": True,
        "totals": {field: sum(sample[field] for sample in samples.values())
                   for field in ("predictions", "baseline_predictions", "matched")},
        "metrics": {name: {
            "standalone": metrics[name], "baseline": baseline_metrics[name],
            "delta": metrics[name] - baseline_metrics[name],
        } for name in ("mean_ap", "nd_score")},
        "samples": samples,
    }


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path, content):
    path.write_text(json.dumps(content, indent=2) + "\n", encoding="utf-8")


def _predict(dataset, model, config, device, use_amp, batch_size, workers):
    is_cuda = device.type == "cuda"
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers, pin_memory=is_cuda)
    predictions = {}
    if is_cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    start = perf_counter()
    with torch.inference_mode():
        for batch in loader:
            images = batch["images"].to(device, non_blocking=is_cuda)
            radar = batch["radar"].to(device, non_blocking=is_cuda)
            matrices = {key: value.to(device, non_blocking=is_cuda) for key, value in batch["matrices"].items()}
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                decoded = model.predict(images, matrices, radar)
            for index, (token, prediction) in enumerate(zip(batch["sample_token"], decoded, strict=True)):
                predictions[token] = format_predictions(
                    prediction, token, batch["ego2global_rotation"][index].numpy(),
                    batch["ego2global_translation"][index].numpy(), config.max_boxes_per_sample,
                )
            if len(predictions) % 10 == 0 or len(predictions) == len(dataset):
                print(f"Predicted {len(predictions)}/{len(dataset)} samples", flush=True)
    if is_cuda:
        torch.cuda.synchronize(device)
    return predictions, {
        "prediction_wall_seconds": perf_counter() - start,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if is_cuda else None,
    }


def evaluate(args):
    from importlib.metadata import version
    from nuscenes import NuScenes
    from nuscenes.eval.common.config import config_factory
    from nuscenes.eval.detection.evaluate import NuScenesEval
    from nuscenes.utils.splits import mini_val

    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    device = torch.device(args.device)
    use_amp = args.precision == "amp_fp16"
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable in this process")
    if use_amp and device.type != "cuda":
        raise ValueError("amp_fp16 requires CUDA; use --precision fp32 for CPU evaluation")

    nusc = NuScenes(version="v1.0-mini", dataroot=str(args.data_root), verbose=False)
    scene_tokens = {scene["token"] for scene in nusc.scene if scene["name"] in mini_val}
    expected = {sample["token"] for sample in nusc.sample if sample["scene_token"] in scene_tokens}
    dataset = NuScenesMiniDataset(args.data_root, prepared_root=args.prepared_root)
    supplied = {info["sample_token"] for info in dataset.infos}
    if not expected or supplied != expected or len(supplied) != len(dataset):
        raise ValueError("Prepared metadata must contain each official mini_val sample exactly once")

    baseline = baseline_metrics = None
    if args.baseline_dir is not None:
        baseline = _read_json(args.baseline_dir / "results_nusc.json")["results"]
        baseline_metrics = _read_json(args.baseline_dir / "metrics_summary.json")
        if baseline.keys() != expected:
            raise ValueError("The baseline must contain the same mini validation sample tokens")

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = use_amp
        torch.backends.cudnn.allow_tf32 = use_amp
        torch.backends.cudnn.benchmark = False
    config = config_factory("detection_cvpr_2019")
    model = R18Detector.from_checkpoint(args.checkpoint).to(device)
    predictions, timings = _predict(dataset, model, config, device, use_amp, args.batch_size, args.workers)
    with args.checkpoint.open("rb") as stream:
        checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()

    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".crn-evaluation-", dir=args.output.parent) as temp:
        staging = Path(temp)
        results_path = staging / "results_nusc.json"
        _write_json(results_path, {"meta": MODALITY, "results": predictions})
        evaluator = NuScenesEval(nusc, config, str(results_path), "mini_val", str(staging), verbose=False)
        metrics = evaluator.main(render_curves=False)
        if baseline is not None:
            _write_json(staging / "baseline_comparison.json",
                        compare_to_baseline(predictions, metrics, baseline, baseline_metrics))
        _write_json(staging / "run.json", {
            "split": "mini_val", "samples": len(predictions), "precision": args.precision,
            "tf32": use_amp if device.type == "cuda" else None,
            "batch_size": args.batch_size, "workers": args.workers,
            "python": platform.python_version(), "torch": torch.__version__,
            "torchvision": torchvision.__version__, "nuscenes_devkit": version("nuscenes-devkit"),
            "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "cuda_runtime": torch.version.cuda if device.type == "cuda" else None,
            "checkpoint_sha256": checkpoint_hash, **timings,
        })
        staging.rename(args.output)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--baseline-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--precision", choices=("fp32", "amp_fp16"),
                        help="Default: amp_fp16 on CUDA, fp32 on CPU.")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--workers", type=int, default=0)
    args = parser.parse_args()
    if args.batch_size < 1 or args.workers < 0:
        parser.error("--batch-size must be positive and --workers must be non-negative")
    if args.precision is None:
        args.precision = "amp_fp16" if args.device == "cuda" else "fp32"
    for name in ("data_root", "prepared_root", "checkpoint", "output", "baseline_dir"):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    try:
        metrics = evaluate(args)
    except ModuleNotFoundError as error:
        if error.name not in ("nuscenes", "scipy"):
            raise
        parser.exit(1, "Install the evaluation extra to evaluate nuScenes mini.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")
    print(f"mini_val mAP {metrics['mean_ap']:.4f}, NDS {metrics['nd_score']:.4f} → {args.output}")


if __name__ == "__main__":
    main()
