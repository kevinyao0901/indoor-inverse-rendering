from run import *
from fetch_transfer import scenes
from refine import unit
import h5py,csv,os
os.chdir(ROOT)
out=Path('transfer')
split={(r['scene_name'],r['camera_name'],int(r['frame_id'])) for r in csv.DictReader(open('metadata_images_split_scene_v1.csv')) if r['split_partition_name']=='test'}
camera={r['scene_name']:r for r in csv.DictReader(open('metadata_camera_parameters.csv'))}
model=load_model()
with open(out/'frames.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['scene','frame','pixels','coverage']+[s+'_'+k for s in ['baseline','plane','room'] for k in ['mean','edge','interior','pct11']])
    for scene in scenes:
        for i in (0,45,90):
            assert (scene,'cam_00',i) in split
            base=str(out/scene/f'frame.{i:04}.')
            bgr=cv2.imread(base+'tonemap.jpg')
            h,w=bgr.shape[:2]
            assert (w,h)==(1024,768)
            c=camera[scene]
            K=[w/(2*float(c['M_cam_from_uv_00'])),h/(2*float(c['M_cam_from_uv_11'])),(w-1)/2,(h-1)/2]
            z=model.infer_image(bgr,392)
            ns=[]
            for method in ('baseline','plane','room'):
                _,n,v=geometry(z,K,method)
                if ns:assert np.array_equal(v,valid)
                valid=v
                assert np.isfinite(n).all()
                np.testing.assert_allclose(np.linalg.norm(n[v],axis=-1),1,atol=2e-5)
                ns.append(n)
            np.savez_compressed(base+'prediction.npz',depth=z,K=K,normal=ns[-1],valid=v)
            with h5py.File(base+'normal_cam.hdf5') as h5:g=h5['dataset'][:].astype('f')*np.array([1,-1,-1],'f')
            gv=np.isfinite(g).all(-1)&(np.linalg.norm(g,axis=-1)>.9)
            gt=unit(g)
            mask=v&gv
            edge=np.zeros_like(mask)
            for axis in [0,1]:
                disc=np.linalg.norm(np.diff(gt,axis=axis),axis=-1)>.52
                if axis==0:edge[1:]|=disc
                else:edge[:,1:]|=disc
            edge=cv2.dilate(edge.astype('uint8'),np.ones((9,9),'uint8'))>0
            row=[scene,i,mask.sum(),mask.sum()/gv.sum()]
            pics=[bgr]
            for n in (ns[0],ns[2],gt):
                pics.append(np.where(mask[...,None],(n*[1,-1,-1]+1)*127.5,0).clip(0,255).astype('uint8')[:,:,::-1])
            for j,n in enumerate(ns):
                e=np.degrees(np.arccos(np.clip((unit(n)*gt).sum(-1),-1,1)))
                row.extend([float(e[mask].mean()),float(e[mask&edge].mean()),float(e[mask&~edge].mean()),float(100*(e[mask]<11.25).mean())])
                if j!=1:
                    heat=cv2.applyColorMap(np.where(mask,e*255/90,0).clip(0,255).astype('uint8'),cv2.COLORMAP_INFERNO)
                    heat[~mask]=0
                    pics.append(heat)
            cv2.imwrite(base+'row.png',np.hstack([cv2.resize(a,(320,240),interpolation=cv2.INTER_AREA) for a in pics]))
            writer.writerow(row);f.flush()
            print(scene,i,row[4],row[8],row[12],flush=True)
