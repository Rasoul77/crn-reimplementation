# CRN-R18 mini validation

The standalone CRN-R18 model was evaluated on all 81 official nuScenes
`mini_val` samples using the published checkpoint converted without tensor
changes. The run used PyTorch 2.7.1+cu118, TorchVision 0.22.1+cu118,
Python 3.12.12, nuScenes devkit 1.2.0, FP16 autocast with TF32 enabled, and
batch size 1 on an NVIDIA GeForce RTX 3090.

| Metric | Standalone | Saved legacy run | Change (percentage points) |
|---|---:|---:|---:|
| mAP | 43.28849% | 43.29621% | −0.00773 |
| NDS | 47.60662% | 47.60943% | −0.00280 |

The standalone run exported 39,954 detections, and the saved legacy run
exported 39,955. A per-sample, one-to-one assignment matched 39,822 boxes of
the same class with centers less than 0.5 m apart in the ground plane. The mean
center distance across matched detections was 0.217 mm. This comparison uses
centers and classes. The mAP and NDS above come from the official detection
evaluator.

Inference and submission formatting took 48.9 seconds, including data loading
and host/device transfers and excluding model loading and official scoring.
Peak PyTorch CUDA allocation was 445.1 MiB. Timing and allocation describe
this run and hardware.

The standalone voxel pool uses exact integer hit counts. Legacy CRN's
non-atomic count updates can lose increments. On the fixed reference sample,
the camera/radar voxel assignments matched exactly, and replay using the same
legacy counts isolated the normalization difference. The full-split metrics
above measure the standalone implementation as a whole.

## Tested environments

| Python | PyTorch | TorchVision | Tested scope |
|---|---|---|---|
| 3.12.12 | 2.7.1+cu118 | 0.22.1+cu118 | Full GPU evaluation and synthetic tests |
| 3.15.2 | 2.15.0+cpu | 0.29.1+cpu | Prepared-data parity, CPU model components, strict checkpoint loading, and synthetic core tests |

The full evaluation environment used NumPy 1.26.4, Pillow 13.0.0, and SciPy
1.17.1. The nuScenes 1.2.0 evaluation dependencies require NumPy 1.x, which
limits the Python 3.15 checks to the core runtime. Follow the [evaluation
instructions](README.md#evaluate-all-81-mini-validation-samples) for a
reproducible command and output layout.
