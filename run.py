"""linear RGB Retinex and metric geometry. No training."""
import argparse, hashlib, json, sys, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT/'deps'), str(ROOT/'upstream/metric_depth')]


def read_rgb(path):
    if path.suffix.lower() == '.hdf5':
        import h5py
        with h5py.File(path) as f:
            x = np.asarray(f['dataset'], np.float32)
        # Approximate Hypersim exposure for display and network input.
        y = x @ np.array([.3,.59,.11], np.float32)
        scale = .8**2.2 / max(np.percentile(y[np.isfinite(y)],90), 1e-5)
        return np.clip(np.nan_to_num(x * np.float32(scale)),0,1)
    img = cv2.imdecode(np.fromfile(path,np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(path)
    x = img[:,:,::-1].astype(np.float32)/255
    return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)


def srgb(x):
    x = np.clip(x,0,1)
    return np.where(x<=.0031308,12.92*x,1.055*x**(1/2.4)-.055)


def retinex(rgb):
    # Shared scalar illumination preserves RGB ratios. Sigma in pixels at width 512.
    lum = rgb @ np.array([.2126,.7152,.0722],np.float32)
    logs = [np.log(np.maximum(cv2.GaussianBlur(lum,(0,0),s*rgb.shape[1]/512),1e-6))
            for s in (5,25,80)]
    for label,log_s in [('ssr',logs[1]),('msr',np.mean(logs,axis=0))]:
        s = np.exp(log_s)
        a = rgb/s[...,None]
        scale = max(float(np.percentile(a,99)),1e-6)
        yield label,a/scale,s*scale


def geometry(z,K,method='room',projection=None,stages=None):
    fx,fy,cx,cy = K
    v,u = np.indices(z.shape,dtype=np.float32)
    rays = np.stack(((u-cx)/fx,(v-cy)/fy,np.ones_like(z)),axis=-1)
    if projection is not None:
        pixels = np.stack((u,v,np.ones_like(z)),axis=-1)
        rays = pixels @ projection.T
        rays = (rays / rays[...,2:]).astype('f')
    xyz = rays*z[...,None]
    # Smooth relative depth errors only for derivatives. Keep raw XYZ for PLY.
    smooth = np.exp(cv2.bilateralFilter(np.log(np.maximum(z,1e-6)).astype('f'),9,.025,2.5))
    surface = rays*smooth[...,None]
    p = surface[1:-1,1:-1]
    dx = surface[1:-1,2:] - surface[1:-1,:-2]
    dy = surface[2:,1:-1] - surface[:-2,1:-1]
    cross = np.cross(dy,dx)
    length = np.linalg.norm(cross,axis=-1,keepdims=True)
    n = cross / np.maximum(length,1e-12)
    n[(n*p).sum(-1)>0] *= -1
    near = cv2.erode(z,np.ones((3,3),np.uint8))
    far = cv2.dilate(z,np.ones((3,3),np.uint8))
    valid = (near>0)&(far<near*1.15)&np.isfinite(z)
    valid[[0,-1],:] = False
    valid[:,[0,-1]] = False
    valid[1:-1,1:-1] &= (length[...,0]>1e-12)&np.isfinite(n).all(-1)
    normals = np.zeros_like(xyz)
    normals[1:-1,1:-1] = n
    normals[~valid] = 0
    if stages is not None:
        stages['baseline'] = normals
    if method != 'baseline':
        from refine import planes, room_axes
        normals = planes(z,K,valid,normals,max(2,round(z.shape[1]/64)),projection)
        if stages is not None:
            stages['plane'] = normals.copy()
        if method == 'room':
            adjusted = room_axes(normals,valid)
            facing = (adjusted*rays).sum(-1)<0
            normals[facing] = adjusted[facing]
    return xyz,normals,valid


def write_cloud(path,xyz,color):
    good = (xyz[...,2]>0)&np.isfinite(xyz).all(-1)
    a = np.empty(good.sum(),dtype=[('xyz','<f4',3),('rgb','u1',3)])
    a['xyz'],a['rgb'] = xyz[good],color[good]
    with path.open('wb') as f:
        f.write((f'ply\nformat binary_little_endian 1.0\nelement vertex {len(a)}\n'
                 'property float x\nproperty float y\nproperty float z\n'
                 'property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n').encode())
        a.tofile(f)


def load_model():
    import torch
    from depth_anything_v2.dpt import DepthAnythingV2
    w = ROOT/'indoor.pth'
    if hashlib.sha256(w.read_bytes()).hexdigest() != 'b782898d8a3e8be1f639de33837ed85e9b4b73e40f8f5e5cd99067588d722545':
        raise ValueError('Incorrect indoor.pth')
    m = DepthAnythingV2(encoder='vits',features=64,out_channels=[48,96,192,384],max_depth=20)
    m.load_state_dict(torch.load(w,map_location='cpu',weights_only=True))
    return m.eval().to('cuda' if torch.cuda.is_available() else 'cpu')


def process(path,out,args,model,direct=None):
    out.mkdir(parents=True,exist_ok=True)
    x = read_rgb(path)
    h,w = x.shape[:2]
    K = args.K or [.886*w,.886*w,(w-1)/2,(h-1)/2]
    if path.with_suffix('.json').exists():
        K = json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))['K']
    if len(K)!=4 or min(K[:2])<=0:
        raise ValueError('K should be [fx, fy, cx, cy]')
    tiles = []
    def save(label,img):
        rgb = np.rint(np.clip(img,0,1)*255).astype('uint8')
        bgr = cv2.cvtColor(rgb,cv2.COLOR_GRAY2BGR) if rgb.ndim==2 else rgb[:,:,::-1].copy()
        cv2.imencode('.png',bgr)[1].tofile(out/(label+'.png'))
        show = cv2.resize(bgr,(360,round(360*h/w)),interpolation=cv2.INTER_AREA)
        show = cv2.copyMakeBorder(show,32,0,0,0,cv2.BORDER_CONSTANT,value=(42,33,24))
        cv2.putText(show,label.replace('_',' '),(12,22),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),1,cv2.LINE_AA)
        tiles.append(show)
        return bgr
    bgr = save('input',srgb(x))
    data = dict(K=np.array(K),rgb=x)
    info = dict(source=str(path),K=K,estimated_K=not args.K and not path.with_suffix('.json').exists())
    for name,a,s in retinex(x):
        data[name+'_albedo'],data[name+'_shading'] = a,s
        save(name+'_albedo',srgb(a))
        save(name+'_shading',srgb(s/max(np.percentile(s,99),1e-6)))
    if model is not None:
        start = time.perf_counter()
        if args.enhanced:
            from geometry_v2 import reconstruct
            z, xyz, n, valid, data['extrapolated'] = reconstruct(
                model, bgr, args.size, K, args.normals)
        else:
            z = model.infer_image(bgr,args.size)
            xyz,n,valid = geometry(z,K,args.normals)
        if direct is not None:
            from direct_normal import two_view
            data["normal_geometry"] = n
            n = two_view(direct, bgr, K, xyz, valid, n, args.multiscale_normals)
        info['enhanced'] = args.enhanced
        info['inference_seconds'] = time.perf_counter()-start
        info['normal_method'] = ('dsine_multi' if args.multiscale_normals else 'dsine_flip') if direct is not None else args.normals
        data.update(depth=z,normal=n,valid=valid)
        info.update(size=args.size,valid_fraction=float(valid.mean()))
        write_cloud(out/'cloud.ply',xyz,bgr[:,:,::-1])
        lo,hi = np.percentile(z,[2,98])
        depth = cv2.applyColorMap(np.clip((hi-z)*255/max(hi-lo,1e-6),0,255).astype('uint8'),cv2.COLORMAP_TURBO)
        save('depth_near_red',depth[:,:,::-1]/255)
        save('normal',np.where(valid[...,None],(n*[1,-1,-1]+1)/2,0))
        save('valid_normal_mask',valid)
        grid = np.vstack([np.hstack([tiles[i] for i in row]) for row in ((0,5,6,7),(1,2,3,4))])
        cv2.imencode('.jpg',grid)[1].tofile(out/'overview.jpg')
    np.savez_compressed(out/'result.npz',**data)
    (out/'meta.json').write_text(json.dumps(info,ensure_ascii=False,indent=2),encoding='utf8')
    print(info)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('input',type=Path,nargs='?',default=ROOT/'assets/room.png')
    p.add_argument('--out',type=Path,default=ROOT/'output')
    p.add_argument('--size',type=int)
    p.add_argument('--K',type=float,nargs=4)
    p.add_argument('--baseline',action='store_true')
    p.add_argument('--normals',choices=['baseline','plane','room'])
    from normal_options import parse_modes
    args = parse_modes(p)
    if args.size is None:
        args.size = 518 if args.enhanced else 392
    src = args.input
    files = [src] if src.is_file() else sorted(f for f in src.rglob('*') if f.is_file() and
             (f.suffix.lower() in ('.jpg','.jpeg','.png') or f.name.endswith('.color.hdf5'))
             and not f.resolve().is_relative_to(args.out.resolve()))
    if not files:
        p.error('No input RGB files')
    direct = None
    if args.direct_normals:
        if args.baseline:
            p.error("--direct-normals requires depth estimation")
        from direct_normal import load_direct
        direct = load_direct()
    model = None if args.baseline else load_model()
    for f in files:
        process(f,args.out/(f.relative_to(src).parent if src.is_dir() else '')/f.stem,args,model,direct)
    if model:
        import torch
        if torch.cuda.is_available():
            print(torch.cuda.get_device_name(),torch.cuda.max_memory_allocated()/2**20,'MiB peak allocated')
