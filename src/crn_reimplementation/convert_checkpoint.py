"""Convert the official CRN-R18 checkpoint into a standalone inference checkpoint."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import pickle
import tempfile

import torch

from .checkpoint import FORMAT, load_strict, read_state_dict
from .model import R18Detector


PREFIXES = {
    "model.backbone_img.": "branches.backbone_img.",
    "model.backbone_pts.": "branches.backbone_pts.",
    "model.fuser.": "fusion_detection.fuser.",
    "model.head.": "fusion_detection.head.",
}


def _remap_state(state):
    mapped = {}
    sections = {}
    for source, target in PREFIXES.items():
        entries = {target + name[len(source):]: tensor for name, tensor in state.items()
                   if name.startswith(source)}
        mapped.update(entries)
        sections[target.removesuffix(".")] = len(entries)
    if len(mapped) != len(state):
        unmatched = sorted(name for name in state if not name.startswith(tuple(PREFIXES)))
        raise ValueError(f"Unmapped checkpoint keys: {unmatched}")
    return mapped, sections


def convert_released_checkpoint(source: Path, output: Path) -> dict:
    """Validate all release tensors and publish a new checkpoint without overwriting files."""
    source = source.expanduser()
    output = output.expanduser()
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}")

    with source.open("rb") as stream:
        source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        released = torch.load(stream, map_location="cpu", weights_only=True)
    state, sections = _remap_state(read_state_dict(released))
    model = R18Detector()
    tensor_count = load_strict(model, state)
    parameter_count = len(dict(model.named_parameters()))
    provenance = {
        "filename": source.name,
        "sha256": source_hash,
        **{key: released[key] for key in ("epoch", "global_step") if type(released.get(key)) is int},
    }

    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".crn-checkpoint-", dir=output.parent) as temp:
        staged = Path(temp) / "checkpoint.pt"
        torch.save({"format": FORMAT, "state_dict": state, "source": provenance}, staged)
        # Publish only a complete file and fail if another conversion created the output.
        os.link(staged, output)
    return {
        "output": str(output),
        "format": FORMAT,
        "source": provenance,
        "tensors": tensor_count,
        "parameter_tensors": parameter_count,
        "buffer_tensors": tensor_count - parameter_count,
        "sections": sections,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = convert_released_checkpoint(args.source, args.output)
    except (OSError, RuntimeError, ValueError, pickle.UnpicklingError) as error:
        parser.exit(1, f"Checkpoint conversion failed: {error}\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
