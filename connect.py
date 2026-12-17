"""Run Retinex and metric geometry on the prepared Hypersim manifest."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from part_a import dip_data as data
from run import ROOT, geometry, load_model, retinex, write_cloud


def projection(cam):
    # Map integer pixel indices to unnormalised OpenCV rays, including half-pixel offset.
    w, h = cam["width"], cam["height"]
    uv = np.array([[2/w, 0, 1/w-1], [0, -2/h, 1-1/h], [0, 0, 1]])
    return np.diag([1, -1, -1]) @ cam["M_cam_from_uv"] @ uv


def predict(s, model, size, out, cloud, enhanced=True, direct=None, multiscale=False):
    cam = s["intrinsics"]
    h, w = cam["height"], cam["width"]
    bgr = cv2.imdecode(np.fromfile(s["input_png"], np.uint8), cv2.IMREAD_COLOR)
    if bgr is None or bgr.shape != (h, w, 3):
        raise ValueError("Input and camera dimensions differ")
    rgb = bgr[:, :, ::-1].astype("f") / 255
    if not np.allclose(rgb, s["input"], atol=.501/255):
        raise ValueError("input.png differs from input_srgb.npy")
    linear = rgb ** s["tonemap"]["gamma"]
    K = [cam["fx"], cam["fy"], cam["cx"]-.5, cam["cy"]-.5]
    T = projection(cam)
    stages = {}
    if enhanced:
        from geometry_v2 import reconstruct
        z, xyz, normal, valid, extrapolated = reconstruct(
            model, bgr, size, K, projection=T, stages=stages)
    else:
        z = model.infer_image(bgr, size)
        xyz, normal, valid = geometry(z, K, projection=T, stages=stages)
    np.testing.assert_allclose(xyz, data.backproject(z, cam), atol=2e-5)
    if cloud:
        write_cloud(out/"cloud.ply", xyz, bgr[:, :, ::-1])
    result = dict(K=np.array(K), projection=T, rgb=linear, depth=z,
                  normal=normal, baseline=stages['baseline'], plane=stages['plane'], valid=valid & s["valid_mask"].astype(bool))
    if direct is not None:
        from direct_normal import two_view
        result["normal_geometry"] = normal
        result["normal"] = two_view(direct, bgr, K, xyz, valid, normal, multiscale)
        result["multiscale"] = np.array(multiscale)
    if enhanced:
        result["extrapolated"] = extrapolated
    for name, a, l in retinex(linear):
        result[name+"_albedo"] = a
        result[name+"_shading"] = l
    return result


def combine(s, result, pred):
    mask = s["valid_mask"].astype(bool)
    result["valid_mask"] = mask
    n = s["gt_normal_opencv"]
    m = result["valid"] & np.isfinite(n).all(-1) & (np.linalg.norm(n, axis=-1) > .9)
    truth = n[m].astype(float)
    truth /= np.linalg.norm(truth, axis=-1, keepdims=True)
    cosine = (result["normal"][m]*truth).sum(-1)
    gt = s["gt_depth_planar"]
    md = mask & np.isfinite(gt) & (gt > 0)
    diff = result["depth"][md]-gt[md]
    rays = data.camera_rays_opencv(s["intrinsics"], *mask.shape)
    # Some public frames have no unit-length reference normals.
    def angular(cos):
        return np.degrees(np.arccos(cos.clip(-1, 1))).mean() if cos.size else np.nan
    front = (rays[m]*truth).sum(-1) < 0
    facing = np.mean(front) if cosine.size else np.nan
    scores = dict(gt_facing_fraction=facing, sample_id=s["sample_id"], intrinsic=pred is not None,
                  normal_deg=angular(cosine),
                  depth_rmse_m=np.sqrt(np.mean(diff**2)), depth_absrel=np.mean(abs(diff)/gt[md]))
    scores["normal_unsigned_deg"] = angular(np.abs(cosine))
    if "normal_geometry" in result:
        # Diagnostic only: reorient the reference, never the prediction.
        scores["normal_visible_deg"] = angular(np.where(front, cosine, -cosine))
        scores["geometry_deg"] = angular((result["normal_geometry"][m]*truth).sum(-1))
    if "normal_mesh" in result:
        scores["calibrated_mesh_deg"] = angular((result["normal_mesh"][m]*truth).sum(-1))
    for stage in ("baseline", "plane"):
        cos = (result[stage][m]*truth).sum(-1)
        scores[stage+"_deg"] = angular(cos)
    scores["normal_pixels"] = int(m.sum())
    methods = ["ssr", "msr"]
    if pred is not None:
        if pred["meta"]["sample_id"] != s["sample_id"] or not pred["meta"]["arrays_are_linear"]:
            raise ValueError("Wrong Intrinsic frame or color space")
        for field, key in [("albedo","intrinsic_albedo"), ("illumination","intrinsic_shading")]:
            arr = pred[field]
            if arr.shape != s["input"].shape or not np.isfinite(arr[mask]).all():
                raise ValueError(f"Invalid {field} for {s['sample_id']}")
            result[key] = arr
        methods.append("intrinsic")
    # One common support per metric. Include zero predictions, never censor by method.
    lum = np.array([.2126, .7152, .0722])
    for field, target in [("albedo",s["gt_albedo"]), ("shading",s["gt_illumination_aligned"] @ lum)]:
        keep = mask & (s["gt_albedo"].max(-1)>0)
        keep &= np.isfinite(target).all(-1) if target.ndim==3 else np.isfinite(target)
        if not keep.any():
            raise ValueError("No valid photometric targets")
        y = target[keep].astype(float)
        for name in methods:
            x = result[name+"_"+field]
            if field=="shading" and x.ndim==3:
                x = x @ lum
            x = x[keep].astype(float)
            scale = max(0., np.sum(x*y)/max(np.sum(x*x), 1e-12))
            scores[name+"_"+field] = np.mean((scale*x-y)**2)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", action="append", help="repeat for several sample IDs")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--size", type=int)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--cloud", action="store_true")
    parser.add_argument("--geometry-only", action="store_true", help="skip Intrinsic inputs")
    parser.add_argument("--reuse-geometry", type=Path, help="load cached results from a geometry-only run")
    parser.add_argument("--orientation-refs", type=Path, help="Separate labelled reference manifest for optional mesh orientation")
    parser.add_argument("--manifest", type=Path, default=data.MANIFEST)
    from normal_options import parse_modes
    args = parse_modes(parser)
    if args.size is None:
        args.size = 518 if args.enhanced else 392
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    cv2.setNumThreads(3)
    with args.manifest.open(encoding="utf-8-sig") as f:
        ids = []
        for r in csv.DictReader(f):
            sid = r["sample_id"]
            if Path(sid).name != sid or sid != data.sample_id(r["scene_name"], r["camera_name"], r["frame_id"]):
                parser.error(f"Invalid manifest row: {sid}")
            if sid in ids:
                parser.error(f"Duplicate sample ID: {sid}")
            ids.append(sid)
    orientation = None
    if args.orientation_refs:
        from orientation import SceneOrientation
        orientation = SceneOrientation(args.orientation_refs, args.manifest)
    if args.only:
        if set(args.only)-set(ids):
            parser.error("Unknown sample ID")
        ids = list(dict.fromkeys(args.only))
    ids = ids[:args.limit]
    if not ids:
        parser.error("Empty selection")
    dest = args.out or ROOT/"output"/("geometry" if args.geometry_only else "joint")
    if args.enhanced and args.out is None:
        dest = dest.with_name(dest.name + "_enhanced")
    if args.direct_normals and args.out is None:
        dest = dest.with_name(dest.name + "_direct")
    if args.multiscale_normals and args.out is None:
        dest = dest.with_name(dest.name + "_multi")
    if orientation and args.out is None:
        dest = dest.with_name(dest.name + "_refs")
    for sid in ids:
        paths = [data.sample_dir(sid)/"input.png"]
        if not args.geometry_only:
            paths.append(data.result_dir(sid)/"illumination.npy")
        for path in paths:
            if not path.is_file():
                parser.error(f"Missing {path}. Prepare samples and run Intrinsic or use --geometry-only.")
    if args.reuse_geometry and (args.cloud or args.geometry_only or args.reuse_geometry.resolve()==dest.resolve()):
        parser.error("Reuse requires a separate joint output directory and no --cloud")
    model = None if args.reuse_geometry else load_model()
    direct = None
    if args.direct_normals and not args.reuse_geometry:
        from direct_normal import load_direct
        direct = load_direct()
    rows = []
    for sid in ids:
        s = data.load_sample(sid)
        pred = None if args.geometry_only else data.load_intrinsic_prediction(sid)
        out = dest/sid
        out.mkdir(parents=True, exist_ok=True)
        if args.reuse_geometry:
            with np.load(args.reuse_geometry/sid/"result.npz") as cached:
                result = dict(cached)
            result.pop("normal_mesh", None)
            if bool(result.get("multiscale", False)) != args.multiscale_normals:
                parser.error("Cached geometry differs from --multiscale-normals")
            if ("normal_geometry" in result) != args.direct_normals:
                parser.error("Cached geometry mode differs from --direct-normals")
            if ("extrapolated" in result) != args.enhanced:
                parser.error("Cached geometry mode mismatch. Use --legacy for old caches or rebuild geometry.")
            np.testing.assert_allclose(result["projection"], projection(s["intrinsics"]))
            np.testing.assert_allclose(result["rgb"], (np.rint(s["input"]*255)/255)**s["tonemap"]["gamma"], atol=1e-6)
        else:
            result = predict(s, model, args.size, out, args.cloud, args.enhanced, direct, args.multiscale_normals)
        if pred is not None:
            original = data.result_dir(sid)/"input.png"
            if original.exists():
                img = cv2.imdecode(np.fromfile(original, np.uint8), cv2.IMREAD_COLOR)
                if img is None or not np.allclose(img[:,:,::-1]/255.,s["input"],atol=.501/255):
                    raise ValueError(f"Stale Intrinsic prediction for {sid}")
        if orientation:
            result["normal_mesh"] = orientation.correct(sid, result["normal"], s["intrinsics"])
        scores = combine(s, result, pred)
        np.savez(out/"result.npz", **result)
        rows.append(scores)
        print(scores, flush=True)
    with (dest/"scores.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
