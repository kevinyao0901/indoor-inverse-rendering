"""Integration contract tests without weights, downloads or GPU."""
import csv
import unittest

import numpy as np

from connect import ROOT, combine, data, geometry, projection


class IntegrationTest(unittest.TestCase):
    def test_camera_and_plane(self):
        with (data.METADATA/"metadata_camera_parameters.csv").open() as f:
            cams = {r["scene_name"]:r for r in csv.DictReader(f)}
        for scene in ("ai_010_004", "ai_024_002"):
            r = cams[scene]
            w, h = 256, 192
            cam = dict(width=w, height=h, M_cam_from_uv=[
                [float(r[f"M_cam_from_uv_{i}{j}"]) for j in range(3)] for i in range(3)])
            # Constant-depth wall: the projective derivative must not introduce tilt.
            z = np.full((h,w), 3., dtype="f")
            xyz, n, valid = geometry(z, [200,200,127.5,95.5], "plane", projection(cam))
            np.testing.assert_allclose(xyz, data.backproject(z, cam), atol=1e-6)
            self.assertGreater(valid.mean(), .95)
            self.assertLess(np.abs(n[valid,:2]).max(), .005)

    def test_manifests(self):
        sets = []
        for path, count in [(data.MANIFEST,50),(ROOT/"extra_test.csv",9)]:
            with path.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len({r["sample_id"] for r in rows}), count)
            self.assertTrue(all(r["split"]=="test" for r in rows))
            sets.append({r["scene_name"] for r in rows})
        self.assertTrue(sets[0].isdisjoint(sets[1]))

    def test_joint_arrays(self):
        image = np.ones((4,5,3), dtype="f")
        gray = image[...,0]
        n = np.zeros_like(image)
        n[...,2] = -1
        mask = gray.astype(bool)
        mask[0,0] = False
        sample = dict(intrinsics={"M_cam_from_uv":np.diag([1,1,-1])}, sample_id="sample", input=image, valid_mask=mask,
                      gt_depth_planar=gray, gt_normal_opencv=n,
                      gt_albedo=image, gt_illumination_aligned=image)
        result = dict(normal=n, baseline=n, plane=n, depth=gray, valid=mask,
                      ssr_albedo=image, msr_albedo=image, ssr_shading=gray, msr_shading=gray)
        pred = dict(meta=dict(sample_id="sample", arrays_are_linear=True),
                    albedo=image*2, illumination=image*3, implied_shading=image*5)
        scores = combine(sample, result, pred)
        self.assertEqual(scores["normal_pixels"], 19)
        self.assertAlmostEqual(scores["intrinsic_shading"], 0)
        np.testing.assert_array_equal(result["intrinsic_shading"], image*3)
        pred["meta"]["sample_id"] = "different"
        with self.assertRaises(ValueError):
            combine(sample, result, pred)


if __name__ == "__main__":
    unittest.main()
