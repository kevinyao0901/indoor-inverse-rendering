import unittest
import numpy as np
from geometry_v2 import extend, infer
from summarize_joint import aggregate


class EnhancedTest(unittest.TestCase):
    def test_range(self):
        z = np.linspace(.1, 20, 10000, dtype='f')
        y = extend(z)
        np.testing.assert_array_equal(y[z <= 18], z[z <= 18])
        self.assertTrue(np.all(np.diff(y) >= 0))
        self.assertTrue(20 < y.max() <= 50)

    def test_flip_alignment(self):
        class Model:
            def infer_image(self, image, size):
                return image[..., 0].astype('f')
        bgr = np.array([[[1,0,0],[8,0,0],[19,0,0]]])
        depth = infer(Model(), bgr)
        np.testing.assert_allclose(depth, bgr[...,0], rtol=1e-5)


    def test_missing_normal(self):
        row = dict(normal_pixels=0, normal_deg=np.nan, baseline_deg=np.nan, depth_rmse_m=5)
        other = dict(normal_pixels=1, normal_deg=12, baseline_deg=18, depth_rmse_m=1)
        cols = ['normal_deg','depth_rmse_m']
        self.assertEqual(aggregate([row, other], cols), [1,1,12,3])
        with self.assertRaises(ValueError):
            aggregate([dict(row, depth_rmse_m=np.nan)], cols)
