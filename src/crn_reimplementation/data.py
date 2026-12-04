"""Model inputs for the CRN-R18 nuScenes mini validation split."""

import json
import operator
import pickle
from pathlib import Path

import numpy as np
from PIL import Image
from pyquaternion import Quaternion
import torch
from torch.utils.data import Dataset


CAMERAS = (
    "CAM_FRONT_LEFT", "CAM_FRONT", "CAM_FRONT_RIGHT",
    "CAM_BACK_LEFT", "CAM_BACK", "CAM_BACK_RIGHT",
)
KEYFRAME_OFFSETS = (0, -2, -4, -6)
SOURCE_HEIGHT, SOURCE_WIDTH = 900, 1600
IMAGE_HEIGHT, IMAGE_WIDTH = 256, 704
IMAGE_SCALE = max(IMAGE_HEIGHT / SOURCE_HEIGHT, IMAGE_WIDTH / SOURCE_WIDTH)
RESIZED_WIDTH = int(SOURCE_WIDTH * IMAGE_SCALE)
RESIZED_HEIGHT = int(SOURCE_HEIGHT * IMAGE_SCALE)
CROP_LEFT = (RESIZED_WIDTH - IMAGE_WIDTH) // 2
CROP_TOP = RESIZED_HEIGHT - IMAGE_HEIGHT
IMAGE_MEAN = np.array([123.675, 116.28, 103.53], dtype=np.float32)
IMAGE_INV_STD = 1.0 / np.array([58.395, 57.12, 57.375], dtype=np.float32).astype(np.float64)
RADAR_MAX_DEPTH = 58.0
RADAR_SWEEPS = 6
RADAR_MAX_POINTS = 1536


def _read_metadata(prepared_root: Path) -> list:
    json_file = prepared_root / "nuscenes_infos_mini_val.json"
    if json_file.is_file():
        return json.loads(json_file.read_text(encoding="utf-8"))
    # Legacy CRN artifacts contain pickled NumPy arrays. Use trusted metadata.
    with (prepared_root / "nuscenes_infos_mini_val.pkl").open("rb") as stream:
        return pickle.load(stream)


def _image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        if image.size != (SOURCE_WIDTH, SOURCE_HEIGHT):
            raise ValueError(f"{path}: expected a {SOURCE_WIDTH}×{SOURCE_HEIGHT} camera image")
        resized = image.convert("RGB").resize((RESIZED_WIDTH, RESIZED_HEIGHT), Image.Resampling.BICUBIC)
        cropped = resized.crop((CROP_LEFT, CROP_TOP, CROP_LEFT + IMAGE_WIDTH, CROP_TOP + IMAGE_HEIGHT))
        # The checkpoint's preprocessing reverses the RGB values returned by Pillow.
        pixels = np.array(cropped, dtype=np.float32)[:, :, ::-1].copy()
    pixels -= IMAGE_MEAN
    np.multiply(pixels, IMAGE_INV_STD, out=pixels)
    return torch.from_numpy(pixels).permute(2, 0, 1)


def _radar_tensor(path: Path, rng: np.random.RandomState) -> torch.Tensor:
    points = np.fromfile(path, dtype="<f4").reshape(-1, 7)
    points = points[points[:, 2] < RADAR_MAX_DEPTH]
    points[:, :2] *= IMAGE_SCALE
    points[:, 0] -= CROP_LEFT
    points[:, 1] -= CROP_TOP
    # Keep the rounding of the evaluation transform around the image center.
    center = np.array([IMAGE_WIDTH / 2, IMAGE_HEIGHT / 2], dtype=np.float32)
    points[:, :2] -= center
    points[:, :2] += center
    coordinates = points[:, :2].astype(np.int16)
    in_bounds = (
        (coordinates[:, 0] >= 0) & (coordinates[:, 0] < IMAGE_WIDTH)
        & (coordinates[:, 1] >= 0) & (coordinates[:, 1] < IMAGE_HEIGHT)
    )
    points = points[in_bounds]
    points = np.concatenate([points[points[:, 6] == sweep] for sweep in range(RADAR_SWEEPS)])
    points = torch.from_numpy(points)
    size = len(points)
    if size > RADAR_MAX_POINTS:
        points = points[rng.choice(size, RADAR_MAX_POINTS, replace=False)]

    radar = torch.full((RADAR_MAX_POINTS, 5), -999.0, dtype=torch.float32)
    if size == 0:
        radar[0] = radar.new_tensor([0.1, RADAR_MAX_DEPTH - 1, 0.1, 0, 0])
    else:
        valid = radar[:len(points)]
        valid[:, 0] = points[:, 0]
        valid[:, 1] = points[:, 2]
        valid[:, 2] = 1.0
        valid[:, 3] = (points[:, 3] - 4.783) / 7.576
        valid[:, 4] = (torch.norm(points[:, 4:6], dim=1) - 0.677) / 1.976
    return radar


def _transform(record: dict) -> torch.Tensor:
    matrix = torch.eye(4, dtype=torch.float32)
    matrix[:3, :3] = torch.from_numpy(Quaternion(record["rotation"]).rotation_matrix)
    matrix[:3, 3] = torch.tensor(record["translation"], dtype=torch.float32)
    return matrix


class NuScenesMiniDataset(Dataset):
    """Load unbatched CRN-R18 inputs from official images and prepared mini data.

    The default PyTorch collator batches the returned tensors and sample tokens.
    Radar subsampling restarts a local random number generator for each sample,
    so results are independent of dataloader workers and access order.
    """

    def __init__(self, data_root: str | Path, *, prepared_root: str | Path | None = None,
                 radar_seed: int = 0):
        self.data_root = Path(data_root).expanduser()
        self.prepared_root = (
            self.data_root if prepared_root is None else Path(prepared_root).expanduser()
        )
        if not 0 <= radar_seed < 2**32:
            raise ValueError("radar_seed must be in [0, 2**32)")
        self.radar_seed = radar_seed
        self.infos = _read_metadata(self.prepared_root)
        self.scene_starts = []
        for index, info in enumerate(self.infos):
            if index == 0 or info["scene_token"] != self.infos[index - 1]["scene_token"]:
                scene_start = index
            self.scene_starts.append(scene_start)

    def __len__(self) -> int:
        return len(self.infos)

    def __getitem__(self, index: int) -> dict:
        index = operator.index(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)

        keyframe = self.infos[index]
        start = self.scene_starts[index]
        frames = [self.infos[max(start, index + offset)]["cam_infos"] for offset in KEYFRAME_OFFSETS]
        rng = np.random.RandomState(self.radar_seed)

        frame_cameras = (len(frames), len(CAMERAS))
        images = torch.empty((*frame_cameras, 3, IMAGE_HEIGHT, IMAGE_WIDTH), dtype=torch.float32)
        radar = torch.empty((*frame_cameras, RADAR_MAX_POINTS, 5), dtype=torch.float32)
        timestamps = torch.empty(frame_cameras, dtype=torch.int64)
        sensor_to_ego = torch.empty((*frame_cameras, 4, 4), dtype=torch.float32)
        sensor_to_sensor = torch.empty_like(sensor_to_ego)
        intrinsics = torch.eye(4, dtype=torch.float32).repeat(*frame_cameras, 1, 1)
        augmentation = intrinsics.clone()
        augmentation[..., 0, 0] = IMAGE_SCALE
        augmentation[..., 1, 1] = IMAGE_SCALE
        augmentation[..., 0, 3] = -CROP_LEFT
        augmentation[..., 1, 3] = -CROP_TOP

        radar_root = self.prepared_root / "radar_pv_filter"
        for camera_index, name in enumerate(CAMERAS):
            global_to_key_ego = _transform(frames[0][name]["ego_pose"]).inverse()
            key_ego_to_sensor = _transform(frames[0][name]["calibrated_sensor"]).inverse()
            # The legacy sampler consumes randomness camera first, then keyframe.
            for frame_index, frame in enumerate(frames):
                camera = frame[name]
                slot = (frame_index, camera_index)
                filename = Path(camera["filename"])
                images[slot] = _image_tensor(self.data_root / filename)
                radar[slot] = _radar_tensor(radar_root / f"{filename.name}.bin", rng)
                timestamps[slot] = camera["timestamp"]

                sweep_ego_to_global = _transform(camera["ego_pose"])
                sweep_sensor_to_ego = _transform(camera["calibrated_sensor"])
                sensor_to_ego[slot] = global_to_key_ego @ sweep_ego_to_global @ sweep_sensor_to_ego
                # Preserve the product order of the legacy float32 transforms.
                sensor_to_sensor[slot] = (
                    key_ego_to_sensor @ global_to_key_ego @ sweep_ego_to_global @ sweep_sensor_to_ego
                ).inverse()
                intrinsics[slot][:3, :3] = torch.tensor(
                    camera["calibrated_sensor"]["camera_intrinsic"], dtype=torch.float32
                )

        poses = [frames[0][name]["ego_pose"] for name in CAMERAS]
        rotation = np.mean([pose["rotation"] for pose in poses], axis=0)
        translation = np.mean([pose["translation"] for pose in poses], axis=0)
        return {
            "images": images,
            "radar": radar,
            "matrices": {
                "sensor2ego_mats": sensor_to_ego,
                "intrin_mats": intrinsics,
                "ida_mats": augmentation,
                "sensor2sensor_mats": sensor_to_sensor,
                "bda_mat": torch.eye(4, dtype=torch.float32),
            },
            "timestamps": timestamps,
            "sample_token": keyframe["sample_token"],
            "ego2global_rotation": torch.from_numpy(rotation),
            "ego2global_translation": torch.from_numpy(translation),
        }
