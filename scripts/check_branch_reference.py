"""Compare CRN-R18 camera and radar outputs against a legacy GPU capture."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import torch

from crn_reimplementation.branches import R18Branches


def _capture_branches(model, inputs, use_amp):
    observed = {}

    def collect(name):
        def hook(_module, args, result):
            tensors = result if isinstance(result, tuple) else (result,)
            observed.setdefault(name, []).append(tuple(value.cpu() for value in tensors))
            if name == "bev_pool":
                observed.setdefault("bev_pool_xy", []).append(args[0].cpu())
        return hook

    modules = {
        "radar_voxelization": model.backbone_pts.pts_voxel_layer,
        "radar_voxel_features": model.backbone_pts.pts_voxel_encoder,
        "radar_context_occupancy": model.backbone_pts,
        "camera_pyramid": model.backbone_img.img_neck,
        "camera_depth_context": model.backbone_img.depth_net,
        "camera_radar_bev": model.backbone_img,
        "bev_pool": model.backbone_img.bev_pool,
    }
    with ExitStack() as stack:
        for name, module in modules.items():
            stack.callback(module.register_forward_hook(collect(name)).remove)
        stack.enter_context(torch.inference_mode())
        stack.enter_context(torch.autocast(device_type="cuda", enabled=use_amp))
        model(inputs["images"], inputs["matrices"], inputs["radar"])
    return observed


def _error(pairs):
    count = 0
    squared_error = 0.0
    squared_reference = 0.0
    absolute_max = 0.0
    for actual, expected in pairs:
        if actual.shape != expected.shape or not torch.isfinite(actual).all():
            raise ValueError(f"Invalid output for expected tensor with shape {expected.shape}")
        delta = (actual.float() - expected.float()).abs()
        count += delta.numel()
        if delta.numel():
            absolute_max = max(absolute_max, delta.max().item())
        squared_error += delta.square().sum().item()
        squared_reference += expected.float().square().sum().item()
    return {
        "max_absolute_error": absolute_max,
        "rmse": (squared_error / max(count, 1)) ** 0.5,
        "relative_rmse": (squared_error / max(squared_reference, 1e-12)) ** 0.5,
    }


def _compare(actual, expected):
    comparisons = {}
    for key, actual_calls in actual.items():
        if key in ("bev_pool", "bev_pool_xy"):
            continue
        pairs = []
        for actual_call, expected_call in zip(actual_calls, expected[key], strict=True):
            expected_tensors = expected_call if isinstance(expected_call, list) else (expected_call,)
            pairs.extend(zip(actual_call, expected_tensors, strict=True))
        if key == "radar_voxelization":
            for value, reference in pairs:
                torch.testing.assert_close(value, reference, rtol=0, atol=0)
        comparisons[key] = _error(pairs)

    if "bev_pool_counts" in expected:
        expected_bev = expected["camera_radar_bev"][0]
        count_pairs, replay_pairs = [], []
        for index, ((mean, count), legacy_count) in enumerate(
                zip(actual["bev_pool"], expected["bev_pool_counts"], strict=True)):
            count_pairs.append((count, legacy_count))
            replay_pairs.append((mean * count.clamp_min(1) / legacy_count.clamp_min(1),
                                 expected_bev[:, index]))
        comparisons["bev_pool_counts"] = _error(count_pairs)
        comparisons["bev_pool_counts"]["different_cells"] = sum(
            (count != legacy).count_nonzero().item() for count, legacy in count_pairs
        )
        comparisons["bev_normalized_with_recorded_legacy_counts"] = _error(replay_pairs)
    if "bev_pool_xy" in expected:
        comparisons["bev_pool_xy"] = {
            "different_assignments": sum(
                (xy != legacy).any(dim=-1).count_nonzero().item()
                for xy, legacy in zip(actual["bev_pool_xy"], expected["bev_pool_xy"], strict=True)
            ),
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--precision", choices=("fp32", "amp_fp16"), default="fp32")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(1, "The legacy branch parity check requires CUDA.\n")

    manifest = json.loads((args.reference / "manifest.json").read_text(encoding="utf-8"))
    settings = manifest["capture"][args.precision]
    torch.backends.cuda.matmul.allow_tf32 = settings["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = settings["cudnn_tf32"]
    torch.backends.cudnn.benchmark = False
    model = R18Branches().eval()
    loaded = model.load_released_weights(args.checkpoint)
    model.cuda()
    inputs = torch.load(args.reference / "inputs.pt", map_location="cuda", weights_only=True)
    expected = torch.load(args.reference / f"{args.precision}.pt", map_location="cpu", weights_only=True)
    torch.cuda.reset_peak_memory_stats()
    observed = _capture_branches(model, inputs, use_amp=args.precision == "amp_fp16")
    comparisons = _compare(observed, expected)
    print(json.dumps({
        "sample_token": manifest["sample_token"],
        "precision": args.precision,
        "checkpoint_entries_loaded": loaded,
        "peak_cuda_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "outputs": comparisons,
    }, indent=2))
    tolerance = 1e-4 if args.precision == "fp32" else 5e-3
    comparable = (
        "radar_voxel_features", "radar_context_occupancy", "camera_pyramid",
        "camera_depth_context", "bev_normalized_with_recorded_legacy_counts",
    )
    for key in comparable:
        if key in comparisons and comparisons[key]["relative_rmse"] > tolerance:
            parser.exit(1, f"{key} exceeds relative RMSE tolerance {tolerance:g}.\n")


if __name__ == "__main__":
    main()
