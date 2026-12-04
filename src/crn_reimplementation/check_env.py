"""Run a native PyTorch and TorchVision operation on the requested device."""

import argparse
import json
import platform

import torch
import torchvision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.exit(1, "CUDA is unavailable in this process.\n")

    device = torch.device(args.device)
    values = torch.arange(4, dtype=torch.float32, device=device).reshape(2, 2)
    torch.testing.assert_close(values @ values, values.new_tensor([[2, 3], [6, 11]]))
    boxes = values.new_tensor([[0, 0, 2, 2], [0, 0, 2, 2]])
    kept = torchvision.ops.nms(boxes, values.new_tensor([0.9, 0.8]), 0.5)
    torch.testing.assert_close(kept, torch.tensor([0], device=device))
    print(json.dumps({
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": torchvision.__version__,
        "torch_cuda": torch.version.cuda,
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
    }, indent=2))


if __name__ == "__main__":
    main()
