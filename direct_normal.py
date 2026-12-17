"""Optional DSINE prediction in the project's camera frame. CUDA only."""
import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parent
SHA256 = "629472c66ea9ec83bab6ba7c957ad7d983bb9c91063a54ad74ff5b8229cbf22f"


def load_direct():
    import torch
    import geffnet

    repo = ROOT / "output/DSINE"
    weights = ROOT / "output/dsine.pt"
    if not torch.cuda.is_available():
        raise RuntimeError("DSINE requires CUDA")
    if not (repo/"models/dsine/v02.py").exists() or not weights.is_file():
        raise FileNotFoundError("See NORMALS.md for the DSINE setup.")
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected DSINE checkpoint")
    # Isolate upstream namespace packages from MiDaS's top-level utils.py.
    from types import ModuleType
    packages = {}
    for name in ("models", "utils"):
        module = ModuleType(name)
        module.__path__ = [str(repo/name)]
        packages[name] = module
    with patch.dict(sys.modules, packages):
        from models.dsine.v02 import DSINE_v02
    args = SimpleNamespace(NNET_encoder_B=5, NNET_decoder_NF=2048,
                           NNET_decoder_BN=False, NNET_decoder_down=8,
                           NNET_learned_upsampling=True, NNET_output_dim=3,
                           NNET_feature_dim=64, NNET_hidden_dim=64,
                           NRN_num_iter_train=5, NRN_num_iter_test=5,
                           NRN_ray_relu=True, NRN_prop_ps=5)
    # The full checkpoint already contains the encoder weights.
    create = geffnet.create_model
    with patch.object(geffnet, "create_model", lambda name, **kw: create(name, pretrained=False)):
        model = DSINE_v02(args)
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True)["model"])
    return model.eval().cuda()


def predict_direct(model, bgr, K):
    import torch
    import torch.nn.functional as F

    h, w = bgr.shape[:2]
    px, py = (-w) % 32, (-h) % 32
    x, y = px // 2, py // 2
    fx, fy, cx, cy = K
    cam = torch.tensor([[[fx, 0, cx+x], [0, fy, cy+y], [0, 0, 1]]],
                       dtype=torch.float32, device="cuda")
    image = torch.from_numpy(bgr[..., ::-1].copy()).cuda().float().permute(2, 0, 1)[None] / 255
    image = F.pad(image, (x, px-x, y, py-y))
    mean = image.new_tensor([.485, .456, .406])[None, :, None, None]
    std = image.new_tensor([.229, .224, .225])[None, :, None, None]
    with torch.inference_mode():
        prediction = model((image-mean)/std, intrins=cam, mode="test")[-1]
    # The network constrains n dot ray to be positive. Here normals face the camera.
    return -prediction[0, :, y:y+h, x:x+w].permute(1, 2, 0).cpu().numpy()


def two_view(model, bgr, K, xyz, valid, fallback, multiscale=False):
    """Fuse in the original camera frame, preserving the geometry validity mask."""
    from refine import unit
    left = predict_direct(model, bgr, K)
    mirrored = list(K)
    mirrored[2] = bgr.shape[1] - 1 - K[2]
    right = predict_direct(model, bgr[:, ::-1], mirrored)[:, ::-1]
    right[..., 0] *= -1
    n = unit(left + right)
    n[(n * xyz).sum(-1) > 0] *= -1
    if multiscale:
        import cv2
        h, w = bgr.shape[:2]
        width, height = round(1.25*w), round(1.25*h)
        if max(width, height) > 1984:
            raise ValueError("DSINE multiscale requires a longest input side <= 1587 pixels")
        larger = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_CUBIC)
        sx, sy = width/w, height/h
        k2 = [K[0]*sx, K[1]*sy, (K[2]+.5)*sx-.5, (K[3]+.5)*sy-.5]
        a = predict_direct(model, larger, k2)
        k2[2] = width-1-k2[2]
        b = predict_direct(model, larger[:, ::-1], k2)[:, ::-1]
        b[..., 0] *= -1
        high = unit(cv2.resize((a+b)*.5, (w, h), interpolation=cv2.INTER_AREA))
        high[(high * xyz).sum(-1) > 0] *= -1
        n = unit(n+high)
    bad = ~np.isfinite(n).all(-1) | (np.linalg.norm(n, axis=-1) < .99)
    n[bad] = fallback[bad]
    n[~valid] = 0
    return n
