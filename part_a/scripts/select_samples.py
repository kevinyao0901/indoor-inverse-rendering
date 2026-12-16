"""Choose 10 official Hypersim test scenes, 5 frames each.

The split is the scene-level v1 split shipped with the dataset. Frames come
from trajectories that Hypersim did not mark as outside the viewing area.
Within a trajectory the five frames are equally spaced, so they are the same
room seen from different positions rather than five near-duplicate views.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dip_data import MANIFEST, METADATA, sample_id

SCENE_TYPES = (
    "Living room",
    "Kitchen",
    "Bedroom",
    "Bathroom",
    "Dining room",
    "Office",
    "Hall",
    "Hotel lobby",
    "Restaurant",
    "Retail space",
)


def trajectory_key(animation: str) -> tuple[str, str]:
    scene, cam_index = animation.rsplit("_cam_", 1)
    return scene, f"cam_{cam_index}"


def choose_frames(frame_ids: list[int], count: int = 5) -> list[int]:
    ordered = np.array(sorted(frame_ids), dtype=int)
    if len(ordered) < count:
        raise ValueError(f"need {count} frames, found {len(ordered)}")
    positions = np.linspace(0, len(ordered) - 1, count)
    chosen = ordered[np.round(positions).astype(int)]
    if len(set(chosen.tolist())) != count:
        raise ValueError(f"frame selection collapsed: {chosen.tolist()}")
    return [int(frame) for frame in chosen]


def main() -> None:
    split = pd.read_csv(METADATA / "metadata_images_split_scene_v1.csv")
    trajectories = pd.read_csv(METADATA / "metadata_camera_trajectories.csv")
    cameras = pd.read_csv(METADATA / "metadata_camera_parameters.csv")

    split = split[
        (split["split_partition_name"] == "test")
        & (split["included_in_public_release"] == True)  # noqa: E712
    ].copy()

    parsed = trajectories["Animation"].map(trajectory_key)
    trajectories["scene_name"] = [item[0] for item in parsed]
    trajectories["camera_name"] = [item[1] for item in parsed]
    scene_type = trajectories["Scene type"].fillna("").str.strip()
    good = ~scene_type.str.startswith("OUTSIDE VIEWING AREA")
    trajectories = trajectories.loc[good].copy()
    trajectories["scene_type"] = scene_type.loc[good].to_numpy()

    counts = (
        split.groupby(["scene_name", "camera_name"])["frame_id"]
        .apply(lambda values: sorted(int(v) for v in values))
        .reset_index(name="frames")
    )
    counts["n_frames"] = counts["frames"].map(len)
    merged = counts.merge(
        trajectories[["scene_name", "camera_name", "scene_type", "Notes"]],
        on=["scene_name", "camera_name"],
        how="inner",
    )
    merged = merged[merged["scene_name"].isin(set(cameras["scene_name"]))]
    merged = merged[merged["n_frames"] >= 20]

    used_volumes: set[str] = set()
    picked_rows = []
    for scene_type_name in SCENE_TYPES:
        pool = merged[merged["scene_type"] == scene_type_name].sort_values(
            ["n_frames", "scene_name", "camera_name"],
            ascending=[False, True, True],
        )
        if pool.empty:
            raise SystemExit(f"no test trajectory for scene type {scene_type_name}")
        choice = None
        for row in pool.itertuples(index=False):
            volume = row.scene_name.rsplit("_", 1)[0]
            if volume not in used_volumes:
                choice = row
                used_volumes.add(volume)
                break
        if choice is None:
            choice = next(pool.itertuples(index=False))
        frames = choose_frames(list(choice.frames), 5)
        notes = "" if pd.isna(choice.Notes) else str(choice.Notes).strip()
        for frame_id in frames:
            picked_rows.append(
                {
                    "sample_id": sample_id(choice.scene_name, choice.camera_name, frame_id),
                    "scene_name": choice.scene_name,
                    "camera_name": choice.camera_name,
                    "frame_id": frame_id,
                    "scene_type": choice.scene_type,
                    "notes": notes,
                    "split": "test",
                    "n_frames_in_trajectory": int(choice.n_frames),
                }
            )

    manifest = pd.DataFrame(picked_rows)
    if manifest["sample_id"].duplicated().any():
        raise SystemExit("duplicate sample ids")
    if manifest.groupby(["scene_name", "camera_name"]).size().nunique() != 1:
        raise SystemExit("not every scene has the same number of frames")
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(MANIFEST, index=False)
    summary = (
        manifest.groupby(["scene_name", "camera_name", "scene_type"], as_index=False)
        .agg(frames=("frame_id", lambda s: " ".join(f"{int(v):04d}" for v in s)))
    )
    print(summary.to_string(index=False))
    print(f"\nwrote {len(manifest)} samples to {MANIFEST}")


if __name__ == "__main__":
    main()
