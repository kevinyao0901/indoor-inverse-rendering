"""Turn downloaded HDF5 frames into the files the rest of the group reads.

Input images use Hypersim's published tone mapper (90th-percentile brightness
mapped so that it is 0.8 after gamma 2.2). Ground-truth illumination is stored
both as the original HDR render and multiplied by that exposure, which is the
scale the decomposition network actually explains.
"""

from __future__ import annotations

import sys
import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dip_data import (
    MANIFEST,
    METADATA,
    camera_rays_opencv,
    distance_to_planar_depth,
    hypersim_normal_to_opencv,
    raw_hdf5,
    sample_dir,
    write_json,
)

GAMMA = 1.0 / 2.2
BRIGHTNESS_PERCENTILE = 90
BRIGHTNESS_TARGET = 0.8


def read_hdf5(path: Path) -> np.ndarray:
    with h5py.File(path, "r") as handle:
        return np.array(handle["dataset"])


def tone_map(color: np.ndarray, valid: np.ndarray) -> tuple[np.ndarray, float]:
    """Official Hypersim operator from scene_generate_images_tonemap.py."""
    brightness = 0.3 * color[..., 0] + 0.59 * color[..., 1] + 0.11 * color[..., 2]
    valid_brightness = brightness[valid]
    if valid_brightness.size == 0:
        scale = 1.0
    else:
        current = float(np.percentile(valid_brightness, BRIGHTNESS_PERCENTILE))
        if current < 1e-4:
            scale = 0.0
        else:
            scale = float(np.power(BRIGHTNESS_TARGET, 1.0 / GAMMA) / current)
    mapped = np.power(np.maximum(scale * color, 0.0), GAMMA)
    return np.clip(mapped, 0.0, 1.0).astype(np.float32), scale


def shading_preview(shading: np.ndarray, valid: np.ndarray) -> np.ndarray:
    brightness = 0.3 * shading[..., 0] + 0.59 * shading[..., 1] + 0.11 * shading[..., 2]
    current = float(np.percentile(brightness[valid], 90)) if np.any(valid) else 1.0
    scale = 0.8 / current if current > 1e-8 else 1.0
    preview = np.power(np.clip(shading * scale, 0.0, 1.0), GAMMA)
    return preview.astype(np.float32)


def save_png(path: Path, image: np.ndarray) -> None:
    array = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def intrinsics_for_scene(row: pd.Series) -> dict:
    width = int(row["settings_output_img_width"])
    height = int(row["settings_output_img_height"])
    matrix = np.array(
        [
            [row["M_cam_from_uv_00"], row["M_cam_from_uv_01"], row["M_cam_from_uv_02"]],
            [row["M_cam_from_uv_10"], row["M_cam_from_uv_11"], row["M_cam_from_uv_12"]],
            [row["M_cam_from_uv_20"], row["M_cam_from_uv_21"], row["M_cam_from_uv_22"]],
        ],
        dtype=np.float64,
    )
    fx = (width / 2.0) / matrix[0, 0]
    fy = (height / 2.0) / matrix[1, 1]
    off_diagonal = matrix.copy()
    off_diagonal[np.diag_indices(3)] = 0.0
    return {
        "width": width,
        "height": height,
        "fx": float(fx),
        "fy": float(fy),
        "cx": width / 2.0,
        "cy": height / 2.0,
        "fov_x_rad": float(row["settings_camera_fov"]),
        "meters_per_asset_unit": float(row["settings_units_info_meters_scale"]),
        "M_cam_from_uv": matrix.round(10).tolist(),
        "M_cam_from_uv_diagonal": bool(np.max(np.abs(off_diagonal)) < 1e-5),
        "convention": "K is OpenCV: x right, y down, z forward. Pixel centers are (x+0.5, y+0.5).",
    }


def finite_stats(array: np.ndarray) -> dict:
    values = np.asarray(array, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return {"min": None, "max": None, "mean": None}
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def prepare_one(row: pd.Series, cameras: pd.DataFrame) -> dict:
    scene = row["scene_name"]
    camera = row["camera_name"]
    frame_id = int(row["frame_id"])
    sid = row["sample_id"]
    folder = sample_dir(sid)
    folder.mkdir(parents=True, exist_ok=True)

    color = read_hdf5(raw_hdf5(scene, camera, frame_id, "color")).astype(np.float32)
    albedo = read_hdf5(raw_hdf5(scene, camera, frame_id, "diffuse_reflectance")).astype(np.float32)
    illumination = read_hdf5(raw_hdf5(scene, camera, frame_id, "diffuse_illumination")).astype(np.float32)
    residual = read_hdf5(raw_hdf5(scene, camera, frame_id, "residual")).astype(np.float32)
    distance = read_hdf5(raw_hdf5(scene, camera, frame_id, "depth_meters")).astype(np.float32)
    normal = read_hdf5(raw_hdf5(scene, camera, frame_id, "normal_cam")).astype(np.float32)
    entity = read_hdf5(raw_hdf5(scene, camera, frame_id, "render_entity_id"))

    if distance.ndim == 3:
        distance = distance[..., 0]
    if normal.shape[-1] != 3:
        raise SystemExit(f"{sid}: expected 3-channel normals, got {normal.shape}")

    distance = np.squeeze(distance)
    entity = np.squeeze(entity)
    height, width = color.shape[:2]
    camera_row = cameras.loc[scene]
    intrinsics = intrinsics_for_scene(camera_row)
    if (intrinsics["width"], intrinsics["height"]) != (width, height):
        raise SystemExit(
            f"{sid}: image is {width}x{height}, camera table says "
            f"{intrinsics['width']}x{intrinsics['height']}"
        )

    valid = (entity != -1) & np.isfinite(distance) & np.all(np.isfinite(color), axis=-1)
    color = np.nan_to_num(color, nan=0.0, posinf=0.0, neginf=0.0)
    albedo = np.nan_to_num(albedo, nan=0.0, posinf=0.0, neginf=0.0)
    illumination = np.nan_to_num(illumination, nan=0.0, posinf=0.0, neginf=0.0)
    residual = np.nan_to_num(residual, nan=0.0, posinf=0.0, neginf=0.0)

    srgb, exposure_scale = tone_map(color, valid)
    linear = np.power(srgb, 2.2).astype(np.float32)
    reconstructed = albedo * illumination + residual
    recon_error = np.abs(reconstructed - color)
    aligned_illumination = (illumination * np.float32(exposure_scale)).astype(np.float32)
    planar = distance_to_planar_depth(distance, intrinsics)
    normal_opencv = hypersim_normal_to_opencv(normal)

    np.save(folder / "input_srgb.npy", srgb)
    np.save(folder / "input_linear.npy", linear)
    np.save(folder / "gt_color_hdr.npy", color)
    np.save(folder / "gt_albedo.npy", albedo)
    np.save(folder / "gt_illumination.npy", illumination)
    np.save(folder / "gt_illumination_aligned.npy", aligned_illumination)
    np.save(folder / "gt_residual.npy", residual)
    np.save(folder / "gt_depth_meters.npy", distance)
    np.save(folder / "gt_depth_planar.npy", planar.astype(np.float32))
    np.save(folder / "gt_normal_cam.npy", normal)
    np.save(folder / "gt_normal_opencv.npy", normal_opencv)
    np.save(folder / "valid_mask.npy", valid)

    save_png(folder / "input.png", srgb)
    save_png(folder / "gt_albedo.png", np.clip(albedo, 0, 1) ** GAMMA)
    save_png(folder / "gt_illumination.png", shading_preview(aligned_illumination, valid))
    depth_vis = planar.copy()
    finite_depth = depth_vis[np.isfinite(depth_vis)]
    if finite_depth.size:
        lo, hi = np.percentile(finite_depth, [2, 98])
        depth_vis = np.clip((depth_vis - lo) / max(hi - lo, 1e-6), 0, 1)
        depth_vis[~np.isfinite(planar)] = 0
    save_png(folder / "gt_depth.png", np.repeat(depth_vis[..., None], 3, axis=-1))
    normal_vis = np.clip(normal_opencv * 0.5 + 0.5, 0, 1)
    normal_vis[~valid] = 0
    save_png(folder / "gt_normal.png", normal_vis)

    write_json(folder / "intrinsics.json", intrinsics)
    write_json(
        folder / "tonemap.json",
        {
            "gamma": 2.2,
            "brightness_percentile": BRIGHTNESS_PERCENTILE,
            "brightness_target_after_gamma": BRIGHTNESS_TARGET,
            "exposure_scale": exposure_scale,
            "formula": "srgb = clip(exposure_scale * hdr, 0, inf) ** (1/2.2), then clip to [0, 1]",
            "input_linear": "input.png ** 2.2, which equals exposure_scale * hdr where the tone mapper did not clip",
            "gt_illumination_aligned": "exposure_scale * diffuse_illumination. Compare Intrinsic illumination against this array.",
        },
    )
    valid_ratio = float(valid.mean())
    facing = normal_opencv[..., 2][valid]
    # OpenCV rays point forward. Hypersim normals use OpenGL, so flip y and z.
    ray_cv = camera_rays_opencv(intrinsics, height, width)
    ray_gl = ray_cv.copy()
    ray_gl[..., 1] *= -1.0
    ray_gl[..., 2] *= -1.0
    facing_ratio = float((np.sum(normal * ray_gl, axis=-1)[valid] < 0).mean()) if np.any(valid) else None
    check = {
        "sample_id": sid,
        "shape_hw": [int(height), int(width)],
        "valid_ratio": valid_ratio,
        "color_equation_mae": float(recon_error[valid].mean()) if np.any(valid) else None,
        "color_equation_max": float(recon_error[valid].max()) if np.any(valid) else None,
        "input_srgb": finite_stats(srgb),
        "gt_albedo": finite_stats(albedo[valid]),
        "gt_illumination_aligned": finite_stats(aligned_illumination[valid]),
        "gt_depth_planar_m": finite_stats(planar),
        "normal_opencv_z_mean": float(facing.mean()) if facing.size else None,
        "normal_faces_camera_ratio": facing_ratio,
        "exposure_scale": exposure_scale,
        "fx": intrinsics["fx"],
        "fy": intrinsics["fy"],
        "pinhole_diagonal": intrinsics["M_cam_from_uv_diagonal"],
    }
    write_json(folder / "check.json", check)
    print(
        f"{sid}  {width}x{height}  valid={valid_ratio:.3f}  "
        f"recon_mae={check['color_equation_mae']:.3e}  "
        f"albedo=[{check['gt_albedo']['min']:.3f},{check['gt_albedo']['max']:.3f}]  "
        f"scale={exposure_scale:.4f}"
    )
    return check


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()
    manifest = pd.read_csv(args.manifest)
    cameras = pd.read_csv(METADATA / "metadata_camera_parameters.csv").set_index("scene_name")
    for record in manifest.to_dict("records"):
        prepare_one(pd.Series(record), cameras)


if __name__ == "__main__":
    main()
