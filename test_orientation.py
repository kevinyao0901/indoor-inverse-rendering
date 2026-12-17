from pathlib import Path
import tempfile
import unittest
import numpy as np
from orientation import SceneOrientation, apply_signs, select_signs, collect_votes


class OrientationTests(unittest.TestCase):
    def test_separate_manifests(self):
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)/'list.csv'
            p.write_text("scene_name,camera_name,frame_id\nai_001_010,cam_00,1\n")
            with self.assertRaises(ValueError):
                SceneOrientation(p, p)

    def test_propagation(self):
        ids = np.ones((20, 20), int)
        n = np.zeros((20, 20, 3))
        n[..., 2] = 1
        votes = collect_votes([(ids, n, n, np.eye(3))])
        signs = select_signs({10: votes}, 15)
        visible = -n
        adj = apply_signs(visible, ids, np.eye(3), signs)
        np.testing.assert_array_equal(adj, n)
        np.testing.assert_array_equal(visible, -n)
        np.testing.assert_array_equal(apply_signs(visible, ids+1, np.eye(3), signs), visible)
        with self.assertRaises(ValueError):
            select_signs({10: votes}, 10)
