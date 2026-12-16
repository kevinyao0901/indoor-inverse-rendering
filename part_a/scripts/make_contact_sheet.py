"""One representative frame per scene: input, albedo, illumination.

The sheet is for the write-up. Numbers in the npy files are the results.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dip_data import MANIFEST, ROOT, result_dir, sample_dir

CELL = 256
LABEL_H = 28
ROW_LABEL_W = 168
PAD = 8
FONT_CANDIDATES = (
    "/System/Library/Fonts/PingFang.ttc",
    "/System/Library/Fonts/STHeiti Light.ttc",
    "/Library/Fonts/Arial Unicode.ttf",
)


def fit(path: Path) -> Image.Image:
    image = Image.open(path).convert("RGB")
    image.thumbnail((CELL, CELL), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (CELL, CELL), (245, 245, 245))
    canvas.paste(image, ((CELL - image.width) // 2, (CELL - image.height) // 2))
    return canvas


def main() -> None:
    manifest = pd.read_csv(MANIFEST)
    # Middle frame of each trajectory, which is the third of the five samples.
    chosen = manifest.groupby(["scene_name", "camera_name"], sort=False).nth(2).reset_index()
    columns = ("input.png", "gt_albedo.png", "albedo.png", "gt_illumination.png", "illumination.png")
    headers = ("输入", "真值反照率", "预测反照率", "真值光照", "预测光照")
    font = None
    for candidate in FONT_CANDIDATES:
        if Path(candidate).exists():
            font = ImageFont.truetype(candidate, 15)
            break
    if font is None:
        font = ImageFont.load_default()
    width = PAD + ROW_LABEL_W + len(columns) * (CELL + PAD)
    height = PAD + LABEL_H + len(chosen) * (CELL + PAD)
    sheet = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    for col, header in enumerate(headers):
        x = PAD + ROW_LABEL_W + col * (CELL + PAD)
        draw.text((x + 8, PAD + 4), header, fill=(20, 20, 20), font=font)
    for row_index, record in enumerate(chosen.to_dict("records")):
        sid = record["sample_id"]
        y = PAD + LABEL_H + row_index * (CELL + PAD)
        draw.text((PAD, y + 8), record["scene_type"], fill=(20, 20, 20), font=font)
        draw.text((PAD, y + 30), sid.replace("_cam_00", ""), fill=(80, 80, 80), font=font)
        paths = [
            sample_dir(sid) / "input.png",
            sample_dir(sid) / "gt_albedo.png",
            result_dir(sid) / "albedo.png",
            sample_dir(sid) / "gt_illumination.png",
            result_dir(sid) / "illumination.png",
        ]
        for col, path in enumerate(paths):
            x = PAD + ROW_LABEL_W + col * (CELL + PAD)
            sheet.paste(fit(path), (x, y))
    destination = ROOT / "results" / "contact_sheet.jpg"
    destination.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(destination, quality=90)
    print(destination)


if __name__ == "__main__":
    main()
