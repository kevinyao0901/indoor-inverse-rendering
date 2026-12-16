"""Compare legacy and enhanced geometry on a Hypersim manifest after downloading its raw files."""
import argparse
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / 'part_a' / 'scripts'))
import numpy as np, pandas as pd, cv2
import prepare_samples as prep, connect as c
cv2.setNumThreads(2)
cams = pd.read_csv(prep.METADATA / 'metadata_camera_parameters.csv').set_index('scene_name')

def frame(r, full=False):

    def load(k):
        return prep.read_hdf5(prep.raw_hdf5(r.scene_name, r.camera_name, r.frame_id, k)).astype('f').squeeze()
    color = load('color')
    z = load('depth_meters')
    m = (load('render_entity_id') != -1) & np.isfinite(z) & np.isfinite(color).all(-1)
    rgb = prep.tone_map(np.nan_to_num(color), m)[0]
    bgr = np.round(rgb[..., ::-1] * 255).astype('uint8').copy()
    if not full:
        return bgr
    cam = prep.intrinsics_for_scene(cams.loc[r.scene_name])
    return (bgr, cam, m, prep.distance_to_planar_depth(z, cam).astype('f'), prep.hypersim_normal_to_opencv(load('normal_cam')))
import geometry_v2 as v

def evaluate(r, model):
    sid = r.sample_id
    bgr, cam, m, d, n = frame(r, True)
    K = [cam['fx'], cam['fy'], cam['cx'] - 0.5, cam['cy'] - 0.5]
    T = c.projection(cam)
    z = [model.infer_image(bgr, 392)]
    a = v.infer(model, bgr)
    new = v.extend(a)
    _, old, mo = c.geometry(z[0], K, projection=T)
    st = {}
    _, newn, mn = c.geometry(a, K, projection=T, stages=st)
    length = np.linalg.norm(n, axis=-1)
    mask = m & np.isfinite(length) & (length > 0.9)
    n = n / np.maximum(length[..., None], 1e-06)
    dm = m & (d > 0) & np.isfinite(d)
    row = dict(id=sid, scene=r.scene_name, far=(d[dm] > 20).mean(), extended=(new[dm] > 20).mean(), coverage_old=mo[m].mean(), coverage_new=mn[m].mean())
    for k, q in [('old', z[0]), ('fused', a), ('new', new)]:
        err = q[dm] - d[dm]
        row[k + '_rmse'] = np.sqrt((err ** 2).mean())
        row[k + '_rel'] = np.mean(abs(err) / d[dm])

    def score(k, p, mm):
        x = (p * n).sum(-1).clip(-1, 1)
        row[k] = np.degrees(np.arccos(x[mm])).mean() if mm.any() else np.nan
        row[k + '_unsigned'] = np.degrees(np.arccos(abs(x[mm]))).mean() if mm.any() else np.nan
    common = mask & mo & mn
    score('old', old, common)
    score('new', newn, common)
    score('original', old, mask & mo)
    score('updated', newn, mask & mn)
    score('plane', st['plane'], common)
    if not common.any():
        score('norm_old', old, m & mo & mn)
        score('norm_new', newn, m & mo & mn)
    return row
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('--out', type=Path, default=Path('output/recheck.csv'))
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    df = pd.read_csv(args.manifest, nrows=args.limit)
    model = c.load_model()
    rows = []
    for r in df.itertuples():
        print(r.sample_id, flush=True)
        rows.append(evaluate(r, model))
    args.out.parent.mkdir(exist_ok=True, parents=True)
    result = pd.DataFrame(rows)
    result.to_csv(args.out, index=False)
    print(result.mean(numeric_only=True))
