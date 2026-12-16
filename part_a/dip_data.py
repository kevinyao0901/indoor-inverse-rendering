"""Shared readers for part A outputs.

Other teammates should import this module instead of guessing file layouts.
Run scripts from anywhere; paths are resolved relative to this file.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RAW = DATA / "raw"
SAMPLES = DATA / "samples"
RESULTS = ROOT / "results" / "intrinsic_v2"
MANIFEST = DATA / "sample_list.csv"
METADATA = ROOT / "metadata"

FINAL_MODALITIES = (
    "color",
    "diffuse_reflectance",
    "diffuse_illumination",
    "residual",
)
GEOMETRY_MODALITIES = (
    "depth_meters",
    "normal_cam",
    "render_entity_id",
)


def sample_id(scene: str, camera: str, frame_id: int) -> str:
    return f"{scene}_{camera}_frame{int(frame_id):04d}"


def sample_dir(sid: str) -> Path:
    return SAMPLES / sid


def result_dir(sid: str) -> Path:
    return RESULTS / sid


def raw_hdf5(scene: str, camera: str, frame_id: int, modality: str) -> Path:
    if modality in FINAL_MODALITIES:
        folder = f"scene_{camera}_final_hdf5"
    elif modality in GEOMETRY_MODALITIES:
        folder = f"scene_{camera}_geometry_hdf5"
    else:
        raise KeyError(modality)
    name = f"frame.{int(frame_id):04d}.{modality}.hdf5"
    return RAW / scene / "images" / folder / name


def read_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def load_intrinsics(sid: str) -> dict:
    return read_json(sample_dir(sid) / "intrinsics.json")


def K_from_intrinsics(intrinsics: dict) -> np.ndarray:
    """OpenCV camera matrix. +Z points in front of the camera, +Y points down."""
    return np.array(
        [
            [intrinsics["fx"], 0.0, intrinsics["cx"]],
            [0.0, intrinsics["fy"], intrinsics["cy"]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


def camera_rays_opencv(intrinsics: dict, height: int, width: int) -> np.ndarray:
    """Ray direction per pixel in the OpenCV camera frame. Not unit length.

    Hypersim stores `M_cam_from_uv`. Pixel centers map to normalized coordinates
    u, v in [-1, 1], with v increasing upward, and the matrix sends [u, v, 1]
    to an OpenGL ray (x right, y up, z backward). The returned array flips y
    and z, so x is right, y is down, and z is forward. A diagonal matrix with
    last entry -1 reduces to the ordinary pinhole ray (x/fx, y/fy, 1).
    """
    matrix = np.asarray(intrinsics["M_cam_from_uv"], dtype=np.float64)
    u = (np.arange(width, dtype=np.float64) + 0.5) / width * 2.0 - 1.0
    v_down = (np.arange(height, dtype=np.float64) + 0.5) / height * 2.0 - 1.0
    uu, vv_down = np.meshgrid(u, v_down)
    vv = -vv_down
    ray_x = matrix[0, 0] * uu + matrix[0, 1] * vv + matrix[0, 2]
    ray_y = matrix[1, 0] * uu + matrix[1, 1] * vv + matrix[1, 2]
    ray_z = matrix[2, 0] * uu + matrix[2, 1] * vv + matrix[2, 2]
    return np.stack((ray_x, -ray_y, -ray_z), axis=-1)


def distance_to_planar_depth(distance_m: np.ndarray, intrinsics: dict) -> np.ndarray:
    """Convert Hypersim Euclidean distance into OpenCV z-depth, in meters.

    `depth_meters` is the distance to the camera center, not the z coordinate.
    Invalid pixels (non-finite distance) stay NaN. The Hall scene is not a
    centered pinhole, so the ray comes from `M_cam_from_uv` rather than fx, fy.
    """
    height, width = distance_m.shape[:2]
    rays = camera_rays_opencv(intrinsics, height, width)
    norm = np.linalg.norm(rays, axis=-1)
    depth = np.asarray(distance_m, dtype=np.float64) * rays[..., 2] / norm
    depth[~np.isfinite(distance_m)] = np.nan
    return depth.astype(np.float32)


def backproject(planar_depth: np.ndarray, intrinsics: dict) -> np.ndarray:
    """Back-project z-depth to a camera-frame point cloud, shape (H, W, 3).

    Axes follow OpenCV: x right, y down, z forward. Invalid depth becomes NaN.
    """
    height, width = planar_depth.shape[:2]
    rays = camera_rays_opencv(intrinsics, height, width)
    z = np.asarray(planar_depth, dtype=np.float64)
    scale = z / rays[..., 2]
    points = rays * scale[..., None]
    points[~np.isfinite(z)] = np.nan
    return points.astype(np.float32)


def hypersim_normal_to_opencv(normal_cam: np.ndarray) -> np.ndarray:
    """Hypersim camera axes are x right, y up, z backward. Flip y and z."""
    normal = np.asarray(normal_cam, dtype=np.float32).copy()
    normal[..., 1] *= -1.0
    normal[..., 2] *= -1.0
    return normal


def si_mse(prediction: np.ndarray, target: np.ndarray, mask: np.ndarray) -> float:
    """Scale-invariant MSE. A single positive scale is fit in closed form.

    Use this for illumination. Albedo can use the same function; a global scale
    is the ambiguity left by I = A * S. Pixels where either array is non-finite
    or non-positive are ignored, in addition to `mask`.
    """
    pred = np.asarray(prediction, dtype=np.float64)
    gt = np.asarray(target, dtype=np.float64)
    valid = np.asarray(mask, dtype=bool)
    if pred.ndim == 3 and valid.ndim == 2:
        valid = np.broadcast_to(valid[..., None], pred.shape)
    valid = valid & np.isfinite(pred) & np.isfinite(gt) & (pred > 1e-8) & (gt > 1e-8)
    if not np.any(valid):
        return float("nan")
    p = pred[valid]
    g = gt[valid]
    scale = np.sum(p * g) / np.sum(p * p)
    return float(np.mean((scale * p - g) ** 2))


def load_sample(sid: str) -> dict:
    """Load inputs, calibration and reference data for one frame."""
    folder = sample_dir(sid)
    intrinsics = read_json(folder / "intrinsics.json")
    tonemap = read_json(folder / "tonemap.json")
    return {
        "sample_id": sid,
        "intrinsics": intrinsics,
        "K": K_from_intrinsics(intrinsics),
        "tonemap": tonemap,
        "input": np.load(folder / "input_srgb.npy"),
        "input_png": folder / "input.png",
        "gt_albedo": np.load(folder / "gt_albedo.npy"),
        "gt_illumination": np.load(folder / "gt_illumination.npy"),
        "gt_illumination_aligned": np.load(folder / "gt_illumination_aligned.npy"),
        "gt_residual": np.load(folder / "gt_residual.npy"),
        "gt_depth_distance": np.load(folder / "gt_depth_meters.npy"),
        "gt_depth_planar": np.load(folder / "gt_depth_planar.npy"),
        "gt_normal_cam": np.load(folder / "gt_normal_cam.npy"),
        "gt_normal_opencv": np.load(folder / "gt_normal_opencv.npy"),
        "valid_mask": np.load(folder / "valid_mask.npy"),
    }


def load_intrinsic_prediction(sid: str) -> dict:
    folder = result_dir(sid)
    return {
        "albedo": np.load(folder / "albedo.npy"),
        "illumination": np.load(folder / "illumination.npy"),
        "implied_shading": np.load(folder / "implied_shading.npy"),
        "residual": np.load(folder / "residual.npy"),
        "meta": read_json(folder / "meta.json"),
    }
