"""Download only the additional Hypersim data for the labelled extension."""
from pathlib import Path

from part_a.scripts.download_samples import extract_scene, member_name
from orientation import SceneOrientation


def main():
    folder = Path(__file__).resolve().parent / "results"
    manifest = folder / "geometry143/manifest.csv"
    refs = folder / "normals143/calibration.csv"
    tables = SceneOrientation(refs, manifest)
    for (scene, camera), indices in sorted(tables.refs.items()):
        members = [f"{scene}/_detail/{camera}/camera_keyframe_orientations.hdf5"]
        members += [member_name(scene, camera, i, key) for i in indices
                    for key in ("normal_cam", "render_entity_id")]
        missing = extract_scene(scene, members)
        if missing:
            raise RuntimeError(f"Missing files for {scene}: {missing}")


if __name__ == "__main__":
    main()
