"""Verify fusion, detection, and decoding from a frozen legacy BEV on CUDA."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path

import numpy as np
import torch

from crn_reimplementation.detection import decode_detections
from crn_reimplementation.fusion_detection import R18FusionDetection


def _relative_rmse(pairs):
    error, magnitude = 0.0, 0.0
    for actual, expected in pairs:
        if actual.shape != expected.shape or not torch.isfinite(actual).all():
            raise ValueError(f"Invalid tensor for expected output shape {tuple(expected.shape)}")
        actual = actual.detach().cpu().float()
        expected = expected.float()
        error += (actual - expected).square().sum().item()
        magnitude += expected.square().sum().item()
    return (error / max(magnitude, 1e-12)) ** 0.5


def _compare_detections(actual, expected):
    boxes = actual["boxes"].cpu().numpy()
    target_boxes = expected["boxes"].numpy()
    scores = actual["scores"].cpu().numpy()
    target_scores = expected["scores"].numpy()
    labels = actual["labels"].cpu().numpy()
    target_labels = expected["labels"].numpy()
    if not (np.isfinite(boxes).all() and np.isfinite(scores).all()):
        raise ValueError("Non-finite decoded predictions")

    # Match by class and nearest xy center, independent of score-tie order.
    distance = np.linalg.norm(boxes[:, None, :2] - target_boxes[None, :, :2], axis=-1)
    same_class = labels[:, None] == target_labels[None, :]
    rows, cols = np.nonzero(same_class & (distance < 0.05))
    selected, selected_target = set(), set()
    pairs = []
    for entry in np.argsort(distance[rows, cols], kind="stable"):
        i, j = int(rows[entry]), int(cols[entry])
        if i not in selected and j not in selected_target:
            selected.add(i)
            selected_target.add(j)
            pairs.append((i, j))

    box_error, score_error = 0.0, 0.0
    if pairs:
        i, j = np.asarray(pairs).T
        delta = boxes[i] - target_boxes[j]
        # Equivalent headings can straddle atan2's ±pi boundary.
        delta[:, 6] = np.arctan2(np.sin(delta[:, 6]), np.cos(delta[:, 6]))
        box_error = float(np.abs(delta).max())
        score_error = float(np.abs(scores[i] - target_scores[j]).max())
    return {
        "predictions": len(boxes),
        "reference": len(target_boxes),
        "matched_within_5_cm": len(pairs),
        "max_box_component_error": box_error,
        "max_score_error": score_error,
        "unmatched_prediction_max_score": max((float(v) for i, v in enumerate(scores)
                                               if i not in selected), default=0.0),
        "unmatched_reference_max_score": max((float(v) for i, v in enumerate(target_scores)
                                              if i not in selected_target), default=0.0),
    }


def _head_pairs(actual, expected):
    for task, reference in zip(actual, expected, strict=True):
        for field in reference:
            yield task[field], reference[field]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--precision", choices=("fp32", "amp_fp16"), default="fp32")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.exit(1, "The legacy detection parity check requires CUDA.\n")

    manifest = json.loads((args.reference / "manifest.json").read_text(encoding="utf-8"))
    settings = manifest["capture"][args.precision]
    torch.backends.cuda.matmul.allow_tf32 = settings["matmul_tf32"]
    torch.backends.cudnn.allow_tf32 = settings["cudnn_tf32"]
    torch.backends.cudnn.benchmark = False

    model = R18FusionDetection().eval()
    loaded = model.load_released_weights(args.checkpoint)
    model.cuda()
    reference = torch.load(args.reference / f"{args.precision}.pt", map_location="cpu", weights_only=True)
    legacy_bev = reference["camera_radar_bev"][0].cuda()
    legacy_fused = reference["fused_bev"][0].cuda()
    legacy_tasks = tuple(task[0] for task in reference["head_outputs"][0])
    recorded = [[] for _ in model.fuser.attn_layers]

    def collect(destination):
        def hook(_module, _args, output):
            destination.append(output.cpu())
        return hook

    torch.cuda.reset_peak_memory_stats()
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        stack.enter_context(torch.autocast(device_type="cuda", enabled=args.precision == "amp_fp16"))
        for layer, destination in zip(model.fuser.attn_layers, recorded, strict=True):
            stack.callback(layer.register_forward_hook(collect(destination)).remove)
        fused = model.fuser(legacy_bev)
        raw_tasks = model.head(fused)
        detections = decode_detections(raw_tasks)[0]
        isolated_head = model.head(legacy_fused)
        isolated_decode = decode_detections(tuple(
            {key: value.cuda() for key, value in task.items()} for task in legacy_tasks
        ))[0]

    attention_errors = [
        _relative_rmse(zip(outputs, reference[f"cross_attention_{index}"], strict=True))
        for index, outputs in enumerate(recorded)
    ]
    report = {
        "sample_token": manifest["sample_token"],
        "precision": args.precision,
        "checkpoint_entries_loaded": loaded,
        "peak_cuda_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        "attention_relative_rmse_by_layer": attention_errors,
        "fused_relative_rmse": _relative_rmse([(fused, reference["fused_bev"][0])]),
        "isolated_head_relative_rmse": _relative_rmse(_head_pairs(isolated_head, legacy_tasks)),
        "head_relative_rmse": _relative_rmse(_head_pairs(raw_tasks, legacy_tasks)),
        "isolated_decode": _compare_detections(isolated_decode, reference["detections"]),
        "detections": _compare_detections(detections, reference["detections"]),
    }
    print(json.dumps(report, indent=2))
    isolated = report["isolated_decode"]
    if (isolated["matched_within_5_cm"] != isolated["predictions"]
            or isolated["matched_within_5_cm"] != isolated["reference"]
            or isolated["max_box_component_error"] > 1e-5 or isolated["max_score_error"] > 1e-6):
        parser.exit(1, "Decoding the legacy head tensors does not reproduce the saved detections.\n")

    errors = (*attention_errors, report["fused_relative_rmse"],
              report["isolated_head_relative_rmse"], report["head_relative_rmse"])
    mixed = args.precision == "amp_fp16"
    if max(errors) > (5e-3 if mixed else 1e-4):
        parser.exit(1, "Fusion or head output exceeds the relative RMSE tolerance.\n")
    result = report["detections"]
    score_tolerance = 5e-4 if mixed else 1e-5
    if (result["max_box_component_error"] > (0.01 if mixed else 0.001)
            or result["max_score_error"] > score_tolerance
            or max(result["unmatched_prediction_max_score"], result["unmatched_reference_max_score"])
            > 0.01 + score_tolerance):
        parser.exit(1, "Decoded predictions differ beyond the fixed-sample tolerances.\n")


if __name__ == "__main__":
    main()
