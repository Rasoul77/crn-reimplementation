# CRN-R18 reimplementation

Standalone PyTorch implementation of CRN-R18 for nuScenes mini evaluation.
It prepares the validation data, converts the official checkpoint, and runs
all 81 mini validation samples without MMCV, MMDetection, or Lightning.
See the [validation report](VALIDATION.md) for scores and compatibility.

The architecture and published checkpoint come from [CRN: Camera Radar Net for
Accurate, Robust, Efficient 3D Perception](https://arxiv.org/abs/2304.00670).
The [original CRN repository](https://github.com/youngskkim/CRN) is the
behavioral reference.

## Set up the environment

For Linux with an NVIDIA GPU and a CUDA 11.8-compatible driver, create a Python
3.12 environment and install the matching PyTorch and TorchVision wheels.

```bash
uv venv --python 3.12 .venv-py312-cu118
uv pip install --python .venv-py312-cu118/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cu118 \
  'torch==2.7.1+cu118' 'torchvision==0.22.1+cu118'
uv pip install --python .venv-py312-cu118/bin/python -e '.[evaluation]'
.venv-py312-cu118/bin/crn-check-env --device cuda
```

For the newer CPU compatibility check, use a stable Python 3.15 interpreter.

```bash
uv venv --python 3.15 .venv-py3152-cpu
uv pip install --python .venv-py3152-cpu/bin/python \
  --extra-index-url https://download.pytorch.org/whl/cpu \
  'torch==2.15.0+cpu' 'torchvision==0.29.1+cpu'
uv pip install --python .venv-py3152-cpu/bin/python -e .
.venv-py3152-cpu/bin/crn-check-env --device cpu
```

The Python 3.15 environment supports the PyTorch runtime and prepared-data
loader. Use the Python 3.12 environment for raw data preparation and scoring.
The nuScenes devkit 1.2.0 requires NumPy 1.x, which has no Python 3.15 wheel.

These smoke checks exercise a PyTorch matrix multiplication and a compiled
TorchVision operator. The package uses the standard PyTorch and TorchVision
wheels. The legacy environment is used only by the optional capture script.

## Prepare and load nuScenes mini validation

Download and extract the [official nuScenes mini dataset](https://www.nuscenes.org/nuscenes#download).
Use the environment with the evaluation extra to prepare its validation split.
The command reads the raw sensor files and writes camera metadata and per-camera
radar projections to a new directory.

```bash
.venv-py312-cu118/bin/python -m crn_reimplementation.prepare_mini \
  --data-root ../data/nuscenes \
  --output artifacts/mini-val-prepared
```

```python
from torch.utils.data import DataLoader
from crn_reimplementation.data import NuScenesMiniDataset

dataset = NuScenesMiniDataset(
    "../data/nuscenes", prepared_root="artifacts/mini-val-prepared"
)
batch = next(iter(DataLoader(dataset, batch_size=1)))
```

The loader returns six cameras and four keyframes per sample. It uses the
earliest keyframe in the scene when the requested history is unavailable.
Each batch has images shaped `[B, 4, 6, 3, 256, 704]`, radar shaped
`[B, 4, 6, 1536, 5]`, calibration and augmentation matrices, timestamps,
sample tokens, and ego poses. Radar subsampling above the point cap uses a
local seed per sample so results are stable across data loader workers.

Existing CRN-prepared data also works. Omit `prepared_root` if
`nuscenes_infos_mini_val.pkl` and `radar_pv_filter/` are in the data root.
Use trusted pickle metadata. The standalone loader uses camera and radar
inputs and does not require the legacy depth targets.

Compare the resulting inputs with a legacy reference bundle using:

```bash
.venv-py312-cu118/bin/python scripts/check_data_reference.py \
  --data-root ../data/nuscenes \
  --prepared-root artifacts/mini-val-prepared \
  --reference artifacts/r18-mini-reference-temporal
```

## Convert the released checkpoint

Download the [official CRN-R18 checkpoint](https://github.com/youngskkim/CRN/releases/download/v1.0/CRN_r18_256x704_128x128_4key.pth)
and convert it once on CPU.

```bash
.venv-py312-cu118/bin/crn-convert-checkpoint \
  --source ../CRN/checkpoints/CRN_r18_256x704_128x128_4key.pth \
  --output artifacts/checkpoints/crn-r18-inference-v1.pt
```

The converter maps every learned parameter and registered buffer by its
original name. It preserves tensor values and dtypes, including batch-norm
statistics and counters, the frustum, voxel geometry, and BEV reference
points.

| Released prefix | Standalone prefix | Tensors |
|---|---|---:|
| `model.backbone_img.` | `branches.backbone_img.` | 222 |
| `model.backbone_pts.` | `branches.backbone_pts.` | 125 |
| `model.fuser.` | `fusion_detection.fuser.` | 111 |
| `model.head.` | `fusion_detection.head.` | 408 |

The converted file contains the format tag, state dictionary, and source
provenance, including the release file's SHA-256. Conversion validates all
names, shapes, and dtypes before writing a new file.

```python
import torch
from crn_reimplementation.model import R18Detector

detector = R18Detector.from_checkpoint("artifacts/checkpoints/crn-r18-inference-v1.pt")
with torch.inference_mode():
    detections = detector.predict(batch["images"], batch["matrices"], batch["radar"])
```

`from_checkpoint` loads strictly on CPU and sets evaluation mode. To use
CUDA, move the model, images, radar, and each calibration tensor to the
same device.

## Evaluate all 81 mini validation samples

After preparing the split and converting the checkpoint, run the evaluator
with the Python 3.12 environment. CUDA defaults to FP16 autocast and CPU
defaults to FP32.

```bash
OMP_NUM_THREADS=2 .venv-py312-cu118/bin/crn-evaluate \
  --data-root ../data/nuscenes \
  --prepared-root artifacts/mini-val-prepared \
  --checkpoint artifacts/checkpoints/crn-r18-inference-v1.pt \
  --output artifacts/eval-mini-val-amp
```

The output contains the submission, official nuScenes summary and detailed
metrics, and a run record with software versions and GPU memory. To also compare
against a saved legacy mini run, add `--baseline-dir /path/to/legacy-output`.
The comparison reports metric deltas and same-class matches within 0.5 m for
each sample.

## Build the release archives

`uv build` writes a wheel and source archive under `dist/`. Install the wheel
with its `evaluation` extra after selecting the desired PyTorch and TorchVision
wheels. From the source checkout, run `python -m unittest discover -s tests -v`.
See [licenses and attribution](THIRD_PARTY_NOTICES.md).

## Capture the original model's reference tensors

Use the original CRN Python environment and GPU with its native operators
already built. The data root needs the prepared `nuscenes_infos_mini_val.pkl`,
`radar_pv_filter/`, and `depth_gt/` data, in addition to the official nuScenes
mini files. The script uses CRN's upstream R18 experiment and selects the mini
validation metadata directly. Use the trusted
[released R18 checkpoint](https://github.com/youngskkim/CRN/releases/download/v1.0/CRN_r18_256x704_128x128_4key.pth),
since the legacy PyTorch environment deserializes it with pickle.

```bash
conda run -n CRN python -s -B scripts/capture_legacy_reference.py \
  --legacy-root ../CRN \
  --data-root ../data/nuscenes \
  --checkpoint ../CRN/checkpoints/CRN_r18_256x704_128x128_4key.pth \
  --baseline-dir ../CRN/outputs/mini_val_crn_r18_clean \
  --output artifacts/r18-mini-reference
```

The default is the first mini validation sample with four distinct keyframes
in the same scene. Pass `--sample-index` to choose another, including index 0
to exercise CRN's scene-boundary padding. `--baseline-dir` is optional and
refers to an existing legacy full-mini evaluation.

- `inputs.pt` contains batched camera images, calibration and augmentation
  matrices, and radar projections.
- `fp32.pt` contains voxelization, camera and radar features, cross-attention,
  fused BEV features, raw head outputs, and decoded detections with autocast
  and TF32 disabled. The original RVT geometry explicitly converts its points
  to FP16. The capture matches the BDA transform to that dtype for the geometry
  call, so that operation retains the original half-precision behavior.
- `amp_fp16.pt` captures the same stages with the legacy CUDA autocast path.
- `manifest.json` records the sample token and pose, camera order and timestamps,
  checkpoint and split metadata hashes, software versions, precision settings,
  and metrics from the saved full-mini run when provided.

The tensor bundles load with `torch.load(path, map_location="cpu", weights_only=True)`
in the standalone environment. Keep the local captures under the ignored
`artifacts/` directory.

## Run the camera and radar branches

`R18Branches` loads the 347 camera and radar entries from the official checkpoint.
It takes `images`, `matrices`, and `radar` from the batched dataset and returns
a `[B, T, 160, 128, 128]` tensor for the fusion stage. Use the same device for
the module and inputs.

```python
import torch
from crn_reimplementation.branches import R18Branches

branches = R18Branches().eval()
branches.load_released_weights("CRN_r18_256x704_128x128_4key.pth")
with torch.inference_mode():
    bev = branches(batch["images"], batch["matrices"], batch["radar"])
```

For GPU parity, use a reference captured with the current
`capture_legacy_reference.py`, which records BEV cell coordinates and
legacy hit counts. Run the checker for both `fp32` and `amp_fp16`.

```bash
.venv-py312-cu118/bin/python scripts/check_branch_reference.py \
  --checkpoint ../CRN/checkpoints/CRN_r18_256x704_128x128_4key.pth \
  --reference artifacts/r18-mini-reference-pooling \
  --precision fp32
```

The legacy CUDA pooling kernel adds feature values atomically, while its count
update can lose increments when several hits reach the same cell. The
standalone branch counts all hits. The checker reports the difference from the
raw legacy BEV output and also compares both sums under the recorded legacy
normalization. The latter isolates branch parity from the legacy counting race.

## Fuse BEV features and decode detections

`R18FusionDetection` implements six deformable cross-attention layers with
PyTorch bilinear sampling, temporal reduction, and the six CenterPoint detection
tasks. Load its 519 checkpoint entries and pass in the BEV tensor returned by
`R18Branches`.

```python
from crn_reimplementation.fusion_detection import R18FusionDetection

detector = R18FusionDetection().eval()
detector.load_released_weights("CRN_r18_256x704_128x128_4key.pth")
detector.to(bev.device)
with torch.inference_mode():
    detections = detector.predict(bev)
```

`predict` returns one dictionary per batch item with `boxes`, `scores`, and
integer `labels`. Boxes use ego-frame bottom centers and the order
`[x, y, z, length, width, height, yaw, vx, vy]`. The decoder applies circle NMS
per task. `detector(bev)` returns the raw task tensors.

To compare against legacy fusion and detection with identical BEV inputs, run
the checker in both precisions.

```bash
.venv-py312-cu118/bin/python scripts/check_detection_reference.py \
  --checkpoint ../CRN/checkpoints/CRN_r18_256x704_128x128_4key.pth \
  --reference artifacts/r18-mini-reference-pooling \
  --precision fp32
```

The checker separately compares the fusion layers, the prediction head on
the saved fused feature, and decoding from the saved raw head outputs. An
`amp_fp16` run also measures which near-threshold detections change after
the full fusion and head computation.
