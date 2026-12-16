"""Run Intrinsic v2 on every prepared sample and on optional real photos.

Outputs are resized back to the input resolution when the network's internal
resize changes it. With resize_conf left unset, 768x1024 Hypersim frames stay
at their native resolution because both sides are multiples of 32.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from skimage.transform import resize

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dip_data import MANIFEST, RESULTS, result_dir, sample_dir, write_json
from offline_backbones import install as install_offline_backbones

install_offline_backbones()

GAMMA = 1.0 / 2.2


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_rgb(path: Path) -> np.ndarray:
    image = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0
    return image


def preview_albedo(albedo: np.ndarray) -> np.ndarray:
    return np.clip(albedo, 0.0, 1.0) ** GAMMA


def preview_shading(shading: np.ndarray) -> tuple[np.ndarray, float]:
    brightness = 0.3 * shading[..., 0] + 0.59 * shading[..., 1] + 0.11 * shading[..., 2]
    finite = brightness[np.isfinite(brightness)]
    current = float(np.percentile(finite, 90)) if finite.size else 1.0
    scale = 0.8 / current if current > 1e-8 else 1.0
    preview = np.power(np.clip(shading * scale, 0.0, 1.0), GAMMA)
    return preview.astype(np.float32), scale


def save_png(path: Path, image: np.ndarray) -> None:
    array = np.clip(np.round(image * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(array).save(path)


def finite_stats(array: np.ndarray) -> dict:
    values = np.asarray(array, dtype=np.float64)
    values = values[np.isfinite(values)]
    return {
        "min": float(values.min()),
        "max": float(values.max()),
        "mean": float(values.mean()),
    }


def match_size(array: np.ndarray, height: int, width: int) -> np.ndarray:
    if array.shape[0] == height and array.shape[1] == width:
        return array.astype(np.float32)
    resized = resize(array, (height, width), order=1, preserve_range=True, anti_aliasing=True)
    return resized.astype(np.float32)


def decompose(models, image: np.ndarray, device: str) -> dict:
    from intrinsic.pipeline import run_pipeline

    started = time.perf_counter()
    with torch.inference_mode():
        results = run_pipeline(
            models,
            image,
            stage=4,
            resize_conf=None,
            linear=False,
            device=device,
        )
    if device == "mps":
        torch.mps.synchronize()
    elapsed = time.perf_counter() - started
    height, width = image.shape[:2]
    albedo = match_size(results["hr_alb"], height, width)
    implied = match_size(results["hr_shd"], height, width)
    illumination = match_size(results["dif_shd"], height, width)
    residual = match_size(results["residual"], height, width)
    return {
        "albedo": albedo,
        "implied_shading": implied,
        "illumination": illumination,
        "residual": residual,
        "network_hw": [int(results["hr_alb"].shape[0]), int(results["hr_alb"].shape[1])],
        "seconds": elapsed,
    }


def write_prediction(folder: Path, image: np.ndarray, prediction: dict, extra: dict) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    albedo_preview = preview_albedo(prediction["albedo"])
    illumination_preview, illumination_preview_scale = preview_shading(prediction["illumination"])
    np.save(folder / "albedo.npy", prediction["albedo"])
    np.save(folder / "illumination.npy", prediction["illumination"])
    np.save(folder / "implied_shading.npy", prediction["implied_shading"])
    np.save(folder / "residual.npy", prediction["residual"])
    save_png(folder / "albedo.png", albedo_preview)
    save_png(folder / "illumination.png", illumination_preview)
    save_png(folder / "input.png", image)
    meta = {
        "model": "intrinsic_v2",
        "weights": "https://github.com/compphoto/Intrinsic/releases/download/v2.0/",
        "resize_conf": None,
        "input_hw": [int(image.shape[0]), int(image.shape[1])],
        "network_hw": prediction["network_hw"],
        "seconds": prediction["seconds"],
        "albedo": finite_stats(prediction["albedo"]),
        "illumination": finite_stats(prediction["illumination"]),
        "implied_shading": finite_stats(prediction["implied_shading"]),
        "illumination_png_scale": illumination_preview_scale,
        "arrays_are_linear": True,
        "png_note": "albedo.png is gamma-encoded for viewing. illumination.png is percentile-scaled and gamma-encoded. Metrics must use the npy files.",
    }
    meta.update(extra)
    write_json(folder / "meta.json", meta)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42, help="seed for per-image ordinal sampling")
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "mps", "cuda"])
    parser.add_argument("--limit", type=int, default=0, help="process only the first N manifest rows, 0 means all")
    parser.add_argument("--only", default="", help="process this sample_id and skip the rest of the manifest")
    parser.add_argument(
        "--real",
        type=Path,
        nargs="*",
        default=[],
        help="extra sRGB photos, for the selfie mentioned in M1",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    args = parser.parse_args()

    device = pick_device(args.device)
    print(f"device={device}")
    from intrinsic.pipeline import load_models

    models = load_models("v2", device=device)

    manifest = pd.read_csv(args.manifest)
    if args.only:
        manifest = manifest[manifest["sample_id"] == args.only]
        if manifest.empty:
            raise SystemExit(f"sample not in manifest: {args.only}")
    if args.limit > 0:
        manifest = manifest.head(args.limit)

    for record in manifest.to_dict("records"):
        sid = record["sample_id"]
        image = load_rgb(sample_dir(sid) / "input.png")
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        print(f"running {sid} {image.shape[1]}x{image.shape[0]}")
        prediction = decompose(models, image, device)
        write_prediction(
            result_dir(sid),
            image,
            prediction,
            {
                "sample_id": sid,
                "seed": args.seed,
                "scene_name": record["scene_name"],
                "camera_name": record["camera_name"],
                "frame_id": int(record["frame_id"]),
                "scene_type": record["scene_type"],
            },
        )
        print(f"  {prediction['seconds']:.1f}s  network {prediction['network_hw']}")

    real_root = RESULTS / "real"
    for path in args.real:
        image = load_rgb(path)
        print(f"running real photo {path.name} {image.shape[1]}x{image.shape[0]}")
        prediction = decompose(models, image, device)
        write_prediction(
            real_root / path.stem,
            image,
            prediction,
            {"source_image": str(path), "has_ground_truth": False},
        )
        print(f"  {prediction['seconds']:.1f}s")


if __name__ == "__main__":
    main()
