"""Validate CRN-R18 inference weights before loading them."""

import torch


FORMAT = "crn-r18-inference-v1"


def read_state_dict(checkpoint):
    if not isinstance(checkpoint, dict) or not isinstance(checkpoint.get("state_dict"), dict):
        raise ValueError("Expected a checkpoint with a state_dict mapping")
    state = checkpoint["state_dict"]
    if not all(isinstance(name, str) and isinstance(tensor, torch.Tensor)
               for name, tensor in state.items()):
        raise ValueError("Checkpoint state_dict must map string names to tensors")
    return state


def _require_exact_names(expected, supplied):
    missing = sorted(expected - supplied)
    unexpected = sorted(supplied - expected)
    if missing or unexpected:
        raise ValueError(f"Checkpoint keys differ: missing={missing}, unexpected={unexpected}")


def load_strict(model, state):
    expected = model.state_dict()
    _require_exact_names(expected.keys(), state.keys())
    for name, target in expected.items():
        tensor = state[name]
        if (tensor.shape, tensor.dtype, tensor.layout) != (target.shape, target.dtype, target.layout):
            raise ValueError(
                f"{name}: expected {tuple(target.shape)}, {target.dtype}, {target.layout}; "
                f"got {tuple(tensor.shape)}, {tensor.dtype}, {tensor.layout}"
            )
    model.load_state_dict(state, strict=True)
    return len(state)


def load_released_sections(model, path, *sections):
    state = read_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    prefixes = tuple(f"model.{name}." for name in sections)
    selected = {key.removeprefix("model."): value for key, value in state.items()
                if key.startswith(prefixes)}
    _require_exact_names(model.state_dict().keys(), selected.keys())
    model.load_state_dict(selected, strict=True)
    return len(selected)


def load_converted_checkpoint(model, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict) or checkpoint.get("format") != FORMAT:
        raise ValueError(f"Expected a converted checkpoint with format {FORMAT!r}")
    return load_strict(model, read_state_dict(checkpoint))
