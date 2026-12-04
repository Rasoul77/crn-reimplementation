"""Compare standalone CRN-R18 inputs with a legacy mini reference capture."""

import argparse
import json
from pathlib import Path

import torch

from crn_reimplementation.data import CAMERAS, NuScenesMiniDataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--prepared-root", type=Path)
    parser.add_argument("--reference", required=True, type=Path)
    args = parser.parse_args()

    manifest = json.loads((args.reference / "manifest.json").read_text(encoding="utf-8"))
    expected = torch.load(args.reference / "inputs.pt", map_location="cpu", weights_only=True)
    dataset = NuScenesMiniDataset(args.data_root, prepared_root=args.prepared_root,
                                 radar_seed=manifest["seed"])
    sample = dataset[manifest["sample_index"]]
    if sample["sample_token"] != manifest["sample_token"]:
        raise ValueError(f"Dataset has a different sample token at index {manifest['sample_index']}")
    if "camera_names" in manifest and tuple(manifest["camera_names"]) != CAMERAS:
        raise ValueError("Camera order differs from the reference")
    if "camera_timestamps" in manifest:
        torch.testing.assert_close(sample["timestamps"], torch.tensor(manifest["camera_timestamps"]))
    for key in ("ego2global_rotation", "ego2global_translation"):
        expected_pose = torch.tensor(manifest[key], dtype=sample[key].dtype)
        torch.testing.assert_close(sample[key], expected_pose, rtol=0, atol=0)

    errors = {}
    for key, tolerance in (("images", 0), ("radar", 1e-6)):
        tensor = expected[key][0]
        torch.testing.assert_close(sample[key], tensor, rtol=0, atol=tolerance)
        errors[key] = (sample[key] - tensor).abs().max().item()
    for key, tensor in expected["matrices"].items():
        actual = sample["matrices"][key]
        reference = tensor[0]
        # Float32 inverse implementations differ between PyTorch 1.9 and 2.x.
        if key in ("sensor2ego_mats", "sensor2sensor_mats"):
            torch.testing.assert_close(actual[..., :3, :3], reference[..., :3, :3], rtol=0, atol=5e-6)
            torch.testing.assert_close(actual[..., :3, 3], reference[..., :3, 3], rtol=0, atol=1e-3)
            torch.testing.assert_close(actual[..., 3, :], reference[..., 3, :], rtol=0, atol=5e-6)
        else:
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)
        errors[key] = (actual - reference).abs().max().item()
    print(json.dumps({"sample_token": sample["sample_token"], "max_absolute_error": errors}, indent=2))


if __name__ == "__main__":
    main()
