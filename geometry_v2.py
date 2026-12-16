"""Optional training-free geometry refinement for the indoor 20 m model."""
import numpy as np


def fuse(left, right):
    """Average aligned inverse depths; right must already be flipped back."""
    return 2 / (1 / np.maximum(left, 1e-6) + 1 / np.maximum(right, 1e-6))


def extend(z):
    """Smooth continuation at 18 m. Beyond 20 m the result is extrapolated."""
    t = np.clip((20 - z) / 2, .001, 1.)
    return np.minimum(z + 6 * (t - 1 - np.log(t)), 50.)


def infer(model, bgr, size=518):
    forward = model.infer_image(bgr, size)
    reverse = model.infer_image(bgr[:, ::-1].copy(), size)[:, ::-1]
    fused = fuse(forward, reverse)
    return fused


def reconstruct(model, bgr, size, K, method="room", projection=None, stages=None):
    """Extrapolate only point ranges. Derivatives use the unsaturated model space."""
    from run import geometry
    surface = infer(model, bgr, size)
    xyz, normal, valid = geometry(surface, K, method, projection, stages)
    depth = extend(surface)
    xyz *= (depth / surface)[..., None]
    return depth, xyz, normal, valid, surface > 18
