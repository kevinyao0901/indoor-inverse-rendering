"""Summarise a run of connect.py and render the middle view of each room."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from part_a import dip_data as data


def aggregate(group, cols):
    normal_keys = {"normal_deg", "normal_unsigned_deg", "plane_deg", "baseline_deg", "gt_facing_fraction",
                   "normal_visible_deg", "geometry_deg", "calibrated_mesh_deg"}
    eligible = [r for r in group if int(r["normal_pixels"]) > 0]
    means = []
    for key in cols:
        rows = eligible if key in normal_keys else group
        values = [float(r[key]) for r in rows]
        if not np.isfinite(values).all():
            raise ValueError(f"Invalid metric: {key}")
        means.append(np.mean(values) if values else np.nan)
    better = sum(float(r["normal_deg"]) < float(r["baseline_deg"]) for r in eligible)
    return [better, len(eligible), *means]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="joint or geometry run folder")
    parser.add_argument("--manifest", type=Path, default=data.MANIFEST)
    args = parser.parse_args()
    with args.manifest.open() as f:
        info = {row["sample_id"]: row for row in csv.DictReader(f)}
    with (args.folder/"scores.csv").open() as f:
        rows = list(csv.DictReader(f))
    if not rows or len(rows) != len(info) or {r["sample_id"] for r in rows} != set(info):
        parser.error("Scores and manifest differ. Supply the matching --manifest and complete all frames.")
    groups = {}
    for r in rows:
        groups.setdefault(info[r["sample_id"]]["scene_name"], []).append(r)
    cols = [k for k in rows[0] if k not in ("sample_id","intrinsic","normal_pixels")]
    with (args.folder/"summary.csv").open("w",newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["scene","count","improved","normal_frames",*cols])
        for scene, group in [*groups.items(),("mean",rows)]:
            writer.writerow([scene, len(group), *aggregate(group, cols)])

    tiles = []
    for scene, group in groups.items():
        sid = sorted(r["sample_id"] for r in group)[len(group)//2]
        with np.load(args.folder/sid/"result.npz") as p:
            def normal(key):
                bgr = ((p[key]*[1,-1,-1]+1)*127.5).clip(0,255).astype("uint8")[:,:,::-1]
                bgr[~p["valid"]] = 0
                return bgr
            def png(folder,name):
                return cv2.imdecode(np.fromfile(folder/name,np.uint8),cv2.IMREAD_COLOR)
            parts = [png(data.sample_dir(sid),"input.png")]
            labels = ["Input"]
            if "intrinsic_shading" in p:
                parts += [png(data.result_dir(sid),k+".png") for k in ["albedo","illumination"]]
                labels += ["Albedo", "Illumination"]
            depth = np.clip(255*(1-p["depth"]/20),0,255).astype("uint8")
            parts += [cv2.applyColorMap(depth,cv2.COLORMAP_TURBO),normal("baseline"),normal("normal")]
            labels += ["Depth 0-20 m", "Original", "Refined"]
            strip = np.hstack([cv2.resize(a,(220,165),interpolation=cv2.INTER_AREA) for a in parts])
            cv2.rectangle(strip,(0,140),(125,165),(30,30,30),-1)
            cv2.putText(strip,scene,(7,158),0,.54,(255,255,255),1,cv2.LINE_AA)
            tiles.append(strip)
    header = np.full((38,strip.shape[1],3),30,np.uint8)
    for j,label in enumerate(labels):
        cv2.putText(header,label,(220*j+8,26),0,.65,(255,255,255),1,cv2.LINE_AA)
    cv2.imencode(".jpg",np.vstack([header,*tiles]))[1].tofile(args.folder/"preview.jpg")


if __name__ == "__main__":
    main()
