import unittest
from unittest.mock import patch
import numpy as np

from direct_normal import two_view


class DirectNormalsTest(unittest.TestCase):
    def test_mirror_intrinsics_normals_and_mask(self):
        image = np.arange(18, dtype="uint8").reshape(2, 3, 3)
        xyz = np.zeros((2, 3, 3), dtype="f")
        xyz[..., 2] = 1
        first = np.full_like(xyz, [0.6, 0, -0.8])
        first[0, 0] = [0, 0, -1]
        reverse = first[:, ::-1].copy()
        reverse[..., 0] *= -1
        valid = np.ones((2, 3), dtype=bool)
        valid[-1, -1] = False
        with patch("direct_normal.predict_direct", side_effect=[first, reverse]) as net:
            out = two_view(None, image, [3, 3, .5, .5], xyz, valid, xyz)
            self.assertEqual(net.call_args.args[2][2], 1.5)
            np.testing.assert_array_equal(net.call_args.args[1], image[:, ::-1])
        np.testing.assert_allclose(out[valid], first[valid])
        self.assertFalse(out[~valid].any())

    def test_facing_and_fallback(self):
        xyz = np.array([[[0, 0, 1], [0, 0, 1]]], dtype="f")
        reverse = xyz.copy()
        reverse[0, 0, 2] = -1
        with patch("direct_normal.predict_direct", side_effect=[xyz, reverse]):
            out = two_view(None, xyz, [2, 2, .5, 0], xyz, np.ones((1, 2), bool), -xyz)
        np.testing.assert_array_equal(out, -xyz)
