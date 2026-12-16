"""Run with Python + numpy from any working directory."""
from pathlib import Path
import numpy as np, csv,json
base=Path(__file__).resolve().parent
rows=[]
def si(x,y):
    x,y=x.astype('d'),y.astype('d')
    alpha=np.sum(x*y)/max(np.sum(x*x),1e-12)
    return np.mean((alpha*x-y)**2)
for file in sorted((base/'input').glob('*.png')):
    key=file.stem
    K=json.loads(file.with_suffix('.json').read_text())['K']
    with np.load(base/'pred'/(key+'.npz')) as f:p=dict(f)
    with np.load(base/'gt'/(key+'.npz')) as f:g=dict(f)
    np.testing.assert_allclose(p['K'],K)
    assert all(np.isfinite(x).all() for x in p.values())
    assert p['depth'].shape==g['depth'].shape==(768,1024)
    assert p['normal'].shape==g['normal'].shape==(768,1024,3)
    m=g['depth_mask']
    z=g['depth'][m]
    e=p['depth'][m]-z
    v=g['normal_mask']&p['valid']
    def unit(x):return x/np.linalg.norm(x,axis=-1,keepdims=True)
    angle=np.degrees(np.arccos(np.clip((unit(p['normal'][v])*unit(g['normal'][v])).sum(-1),-1,1)))
    r=dict(AbsRel=np.mean(abs(e)/z),RMSE_m=np.sqrt(np.mean(e**2)),normal_deg=angle.mean(),coverage=v.sum()/g['normal_mask'].sum())
    mask=g['photo_mask']
    for name in ('ssr','msr'):
        r[name+'_A']=si(p[name+'_albedo'][mask],g['albedo'][mask])
        r[name+'_S']=si(p[name+'_shading'][mask],g['shading'][mask]@np.array([.2126,.7152,.0722]))
    rows.append([key,*r.values()])
assert len(rows)==18
rows.append(['mean',*np.mean([x[1:] for x in rows],axis=0)])
with open(base/'scores.csv','w',newline='') as f:
    writer=csv.writer(f)
    writer.writerow(['id',*r.keys()])
    for row in rows:writer.writerow([row[0],*[round(float(x),6) for x in row[1:]]])
print((base/'scores.csv').read_text())
