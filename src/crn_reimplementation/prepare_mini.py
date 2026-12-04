"""Prepare CRN-R18 mini_val metadata and radar projections from raw nuScenes."""

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
from pyquaternion import Quaternion

from .data import CAMERAS, SOURCE_HEIGHT, SOURCE_WIDTH


RADAR_CHANNELS = (
    "RADAR_FRONT", "RADAR_FRONT_LEFT", "RADAR_FRONT_RIGHT", "RADAR_BACK_LEFT", "RADAR_BACK_RIGHT",
)
PREPARATION_SWEEPS = 8
RADAR_INVALID_STATES = [0, 4, 8, 9, 10, 11, 12, 15, 16, 17]
RADAR_DYNAMIC_STATES = list(range(8))
RADAR_AMBIGUITY_STATES = [3]
MIN_DISTANCE = 0.1
MAX_DISTANCE = 100.0


def _mini_val_samples(dataset, scene_names):
    for scene in dataset.scene:
        if scene["name"] in scene_names:
            token = scene["first_sample_token"]
            while token:
                sample = dataset.get("sample", token)
                yield sample
                token = sample["next"]


def _sensor_metadata(dataset, sample_data):
    return {
        "filename": sample_data["filename"],
        "timestamp": sample_data["timestamp"],
        "ego_pose": dataset.get("ego_pose", sample_data["ego_pose_token"]),
        "calibrated_sensor": dataset.get("calibrated_sensor", sample_data["calibrated_sensor_token"]),
    }


def _radar_in_lidar(dataset, sample, lidar):
    from nuscenes.utils.data_classes import RadarPointCloud
    from nuscenes.utils.geometry_utils import transform_matrix

    reference_pose = lidar["ego_pose"]
    reference_sensor = lidar["calibrated_sensor"]
    lidar_rotation = Quaternion(reference_sensor["rotation"])
    lidar_from_ego = transform_matrix(reference_sensor["translation"], lidar_rotation, inverse=True)
    ego_from_global = transform_matrix(
        reference_pose["translation"], Quaternion(reference_pose["rotation"]), inverse=True
    )
    lidar_from_global = lidar_from_ego @ ego_from_global
    lidar_time = 1e-6 * lidar["timestamp"]
    clouds = []

    for channel in RADAR_CHANNELS:
        token = sample["data"][channel]
        for sweep in range(PREPARATION_SWEEPS):
            if not token:
                break
            record = dataset.get("sample_data", token)
            radar = _sensor_metadata(dataset, record)
            pose = radar["ego_pose"]
            sensor = radar["calibrated_sensor"]
            radar_rotation = Quaternion(sensor["rotation"])
            global_from_ego = transform_matrix(pose["translation"], Quaternion(pose["rotation"]))
            ego_from_radar = transform_matrix(sensor["translation"], radar_rotation)
            cloud = RadarPointCloud.from_file(
                str(Path(dataset.dataroot) / radar["filename"]),
                invalid_states=RADAR_INVALID_STATES,
                dynprop_states=RADAR_DYNAMIC_STATES,
                ambig_states=RADAR_AMBIGUITY_STATES,
            )
            cloud.transform(lidar_from_global @ global_from_ego @ ego_from_radar)

            velocity = np.vstack((cloud.points[8:10], np.zeros(cloud.nbr_points())))
            velocity = lidar_rotation.rotation_matrix.T @ (radar_rotation.rotation_matrix @ velocity)
            cloud.points[8:10] = velocity[:2]
            cloud.points[:2] += cloud.points[8:10] * (lidar_time - 1e-6 * radar["timestamp"])
            cloud.points[-1] = sweep
            clouds.append(cloud.points[[0, 1, 2, 5, 8, 9, 17]].T)
            token = record["prev"]

    points = np.concatenate(clouds).astype(np.float32)
    distances = np.linalg.norm(points[:, :2], axis=1)
    return points[(distances > MIN_DISTANCE) & (distances < MAX_DISTANCE)]


def _radar_in_global(points, lidar):
    from nuscenes.utils.data_classes import LidarPointCloud

    # Keep the float32 point storage between transforms as in CRN preparation.
    cloud = LidarPointCloud(points[:, :4].T.copy())
    for record in (lidar["calibrated_sensor"], lidar["ego_pose"]):
        cloud.rotate(Quaternion(record["rotation"]).rotation_matrix)
        cloud.translate(np.array(record["translation"]))
    return cloud.points


def _project_radar(global_points, features, camera):
    from nuscenes.utils.data_classes import LidarPointCloud
    from nuscenes.utils.geometry_utils import view_points

    cloud = LidarPointCloud(global_points.copy())
    calibration = camera["calibrated_sensor"]
    for record in (camera["ego_pose"], calibration):
        cloud.translate(-np.array(record["translation"]))
        cloud.rotate(Quaternion(record["rotation"]).rotation_matrix.T)
    depth = cloud.points[2]
    pixels = view_points(cloud.points[:3], np.array(calibration["camera_intrinsic"]), normalize=True)
    valid = (
        (depth > MIN_DISTANCE) & (depth < MAX_DISTANCE)
        & (pixels[0] > 1) & (pixels[0] < SOURCE_WIDTH - 1)
        & (pixels[1] > 1) & (pixels[1] < SOURCE_HEIGHT - 1)
    )
    return np.column_stack((pixels[:2, valid].T, depth[valid], features[valid])).astype("<f4")


def prepare_mini(data_root: Path, output: Path) -> int:
    """Write all mini_val camera metadata and projections to a new directory."""
    from nuscenes import NuScenes
    from nuscenes.utils.splits import mini_val

    if output.exists():
        raise FileExistsError(output)
    dataset = NuScenes(version="v1.0-mini", dataroot=str(data_root), verbose=False)
    output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(prefix=".prepare-mini-", dir=output.parent) as temp:
        staging = Path(temp)
        projections = staging / "radar_pv_filter"
        projections.mkdir()
        metadata = []
        for sample in _mini_val_samples(dataset, set(mini_val)):
            lidar = _sensor_metadata(dataset, dataset.get("sample_data", sample["data"]["LIDAR_TOP"]))
            points = _radar_in_lidar(dataset, sample, lidar)
            global_points = _radar_in_global(points, lidar)
            cameras = {}
            for name in CAMERAS:
                camera = _sensor_metadata(dataset, dataset.get("sample_data", sample["data"][name]))
                cameras[name] = camera
                filename = Path(camera["filename"]).name
                _project_radar(global_points, points[:, 3:], camera).tofile(projections / f"{filename}.bin")
            metadata.append({
                "sample_token": sample["token"],
                "scene_token": sample["scene_token"],
                "cam_infos": cameras,
            })
        if not metadata:
            raise ValueError(f"No mini validation samples found under {data_root}")
        (staging / "nuscenes_infos_mini_val.json").write_text(json.dumps(metadata), encoding="utf-8")
        staging.rename(output)
    return len(metadata)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    try:
        count = prepare_mini(args.data_root.expanduser().resolve(), args.output.expanduser().resolve())
    except ModuleNotFoundError as error:
        if error.name != "nuscenes":
            raise
        parser.exit(1, "Install the evaluation extra to prepare data from raw nuScenes files.\n")
    except FileExistsError:
        parser.exit(1, f"Output already exists: {args.output}\n")
    print(f"Prepared {count} mini validation samples in {args.output}")


if __name__ == "__main__":
    main()
