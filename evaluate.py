from run import *
import h5py,csv,shutil,os,subprocess
from concurrent.futures import ThreadPoolExecutor
os.chdir(ROOT)
cv2.setNumThreads(2)
out=Path('handoff18')
for d in ['input','gt','pred','preview']:(out/d).mkdir(exist_ok=True,parents=True)
Path('clouds18').mkdir(exist_ok=True)
records=list(csv.DictReader(open('transfer/frames.csv')))
def prepare(row):
    scene,i=row['scene'],int(row['frame'])
    src=f'transfer/{scene}/frame.{i:04}.'
    key=f'{scene}_cam_00_{i:04}'
    bgr=cv2.imread(src+'tonemap.jpg')
    h,w=bgr.shape[:2]
    with np.load(src+'prediction.npz') as f:p=dict(f)
    K=p['K'].tolist()
    fx,fy,cx,cy=K
    img=out/'input'/(key+'.png')
    assert cv2.imwrite(str(img),bgr)
    img.with_suffix('.json').write_text(json.dumps(dict(K=K,split='test',width=w,height=h),indent=2))
    p['rgb']=read_rgb(img)
    for label,a,s in retinex(p['rgb']):
        p[label+'_albedo']=a
        p[label+'_shading']=s
        np.testing.assert_allclose(a*s[...,None],p['rgb'],atol=1e-6)
    def read(field):
        with h5py.File(src+field+'.hdf5') as f:return f['dataset'][:].astype('f')
    v,u=np.indices((h,w),dtype='f')
    rays=np.stack([(u-cx)/fx,(v-cy)/fy,np.ones_like(u)],axis=-1)
    write_cloud(Path('clouds18')/(key+'.ply'),rays*p['depth'][...,None],bgr[:,:,::-1])
    z=read('depth_meters')/np.linalg.norm(rays,axis=-1)
    n=read('normal_cam')*np.array([1,-1,-1],'f')
    a=read('diffuse_reflectance')
    s=read('diffuse_illumination')
    valid=np.isfinite(z)&(z>0)
    nv=valid&np.isfinite(n).all(-1)&(np.linalg.norm(n,axis=-1)>.9)
    pv=valid&np.isfinite(a).all(-1)&np.isfinite(s).all(-1)&(a.max(-1)>0)
    assert (nv&p['valid']).sum()==int(row['pixels']),key
    np.savez_compressed(out/'gt'/(key+'.npz'),depth=z,normal=n,albedo=a,shading=s,depth_mask=valid,normal_mask=nv,photo_mask=pv)
    np.savez_compressed(out/'pred'/(key+'.npz'),**p)
    preview=np.where(p['valid'][...,None],(p['normal']*[1,-1,-1]+1)*127.5,0).clip(0,255).astype('uint8')
    assert cv2.imwrite(str(out/(key+'_normal.png')),preview[:,:,::-1])
    print(key,flush=True)
with ThreadPoolExecutor(4) as pool:list(pool.map(prepare,records))
(out/'check.py').write_text(Path('score.py').read_text())
shutil.copy('transfer/frames.csv',out/'metrics.csv')
shutil.copy('transfer/overview.jpg',out/'comparison.jpg')
for path in Path('transfer').glob('ai_*.jpg'):shutil.copy(path,out/'preview')
subprocess.run([sys.executable,str(out/'check.py')],check=True)
