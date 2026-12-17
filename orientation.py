"""Optional transfer of orientation signs from separate labelled reference views.

Requires persistent renderer IDs and camera rotations. Not a single-RGB method.
"""
import numpy as np


def face_ids(normals, rotation):
    """Quantize visible normals by nearest signed world axis."""
    world = normals @ (rotation.astype('f') * [1., -1., -1.]).astype('f').T
    axis = np.argmax(np.abs(world), axis=-1)
    component = np.take_along_axis(world, axis[..., None], axis=-1)[..., 0]
    return 2 * axis + (component < 0)


def collect_votes(references):
    """Each reference carries IDs, annotated OpenCV normals, rays and camera-to-world R."""
    counts = {}
    for ids, raw, rays, rotation in references:
        dot = (raw * rays).sum(-1)
        good = (ids >= 0) & (np.linalg.norm(raw, axis=-1) > .9) & (abs(dot) > .08)
        back = dot[good] > 0
        visible = raw[good].copy()
        visible[back] *= -1
        keys = 6 * ids[good].astype('int64') + face_ids(visible, rotation)
        for key, total, reverse in zip(*_votes(keys, back)):
            a, b = counts.get(int(key), (0, 0))
            counts[int(key)] = (a + int(total), b + int(reverse))
    return counts


def select_signs(votes, target_frame, bandwidth=10.0):
    """Weight nearby views of the same trajectory more strongly."""
    if target_frame in votes:
        raise ValueError("A target frame must not be a reference")
    if bandwidth <= 0:
        raise ValueError("Expected positive bandwidth")
    counts = {}
    for frame, table in votes.items():
        weight = .02 + np.exp(-.5 * ((frame-target_frame)/bandwidth)**2)
        for key, (num, back) in table.items():
            total, reverse, support = counts.get(key, (0., 0., 0))
            counts[key] = total + num*weight, reverse + back*weight, support + num
    return {key for key, (total, reverse, support) in counts.items()
            if support >= 100 and reverse > .6 * total}


def _votes(keys, back):
    unique, index, total = np.unique(keys, return_inverse=True, return_counts=True)
    return unique, total, np.bincount(index.ravel(), weights=back)


def apply_signs(normals, ids, rotation, signs):
    corrected = normals.copy()
    if signs:
        key = 6 * ids.astype("int64") + face_ids(normals, rotation)
        corrected[np.isin(key, list(signs)) & (ids >= 0)] *= -1
    return corrected


class SceneOrientation:
    """Auxiliary Hypersim-only output. Never uses scored normal maps for calibration."""

    def __init__(self, reference_csv, target_csv):
        import csv
        def read(path):
            with open(path, encoding="utf-8-sig", newline="") as f:
                return [(r["scene_name"], r["camera_name"], int(r["frame_id"]))
                        for r in csv.DictReader(f)]
        refs = read(reference_csv)
        self.targets = set(read(target_csv))
        if set(refs) & self.targets:
            raise ValueError("Calibration and evaluation frames overlap")
        if not refs or len(refs) != len(set(refs)):
            raise ValueError("Expected unique reference views")
        self.refs = {}
        self.tables = {}
        for scene, camera, index in refs:
            self.refs.setdefault((scene, camera), []).append(index)

    def correct(self, sid, normals, camera):
        from part_a import dip_data as data
        import h5py
        def read(path):
            with h5py.File(path) as f:
                return np.asarray(f["dataset"])

        prefix, number = sid.rsplit("_frame", 1)
        scene, cam_id = prefix.rsplit("_cam_", 1)
        cam = "cam_" + cam_id
        target = int(number)
        if (scene, cam, target) not in self.targets:
            raise ValueError("Unlisted target")
        def entities(i):
            return read(data.raw_hdf5(scene, cam, i, "render_entity_id")).squeeze().astype("i")

        if (scene, cam) not in self.tables:
            rots = read(data.RAW/scene/"_detail"/cam/"camera_keyframe_orientations.hdf5")
            rays = data.camera_rays_opencv(camera, *normals.shape[:2]).astype("f")
            votes = {}
            for i in self.refs[scene, cam]:
                raw = read(data.raw_hdf5(scene, cam, i, "normal_cam"))
                ref = data.hypersim_normal_to_opencv(raw)
                votes[i] = collect_votes([(entities(i)[::3, ::3], ref[::3, ::3],
                                           rays[::3, ::3], rots[i])])
            self.tables[scene, cam] = rots, votes
        rots, votes = self.tables[scene, cam]
        return apply_signs(normals, entities(target), rots[target], select_signs(votes, target))
