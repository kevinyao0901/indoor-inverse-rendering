from run import *
import csv,os
os.chdir(ROOT)
cv2.setNumThreads(3)
h=Path('handoff18')
rows=[]
def angle(n,g):
    x=n.astype('d');y=g.astype('d')
    return np.degrees(np.arccos(np.clip(np.sum(x*y,-1)/np.maximum(1e-12,np.linalg.norm(x,axis=-1)*np.linalg.norm(y,axis=-1)),-1,1)))
def si(x,y):
    x=x.astype('d');y=y.astype('d')
    a=np.sum(x*y)/np.sum(x*x)
    return np.mean((x*a-y)**2)
for row,me in zip(csv.DictReader(open(h/'scores.csv')),csv.DictReader(open(h/'metrics.csv'))):
 k=row['id']
 assert k==me['scene']+'_cam_00_'+me['frame'].zfill(4)
 with np.load(h/'pred'/(k+'.npz')) as f:p=dict(f)
 with np.load(h/'gt'/(k+'.npz')) as f:g=dict(f)
 z=g['depth'].astype('d');d=p['depth'].astype('d')
 r={'frame':k}
 for label,v in [('all',g['depth_mask']),('le20',g['depth_mask']&(z<=20))]:
    e=d[v]-z[v]
    r[label+'_rmse']=np.sqrt(np.mean(e**2));r[label+'_abs']=np.mean(abs(e)/z[v])
 r['far_frac']=1-(g['depth_mask']&(z<=20)).sum()/g['depth_mask'].sum()
 r['photo_frac']=g['photo_mask'].mean()
 m=g['photo_mask'];y=g['shading'][m]@np.array([.2126,.7152,.0722])
 for name in ['ssr','msr']:
    r[name+'_A']=si(p[name+'_albedo'][m],g['albedo'][m])
    r[name+'_S']=si(p[name+'_shading'][m],y)
 for a,b in [('all_rmse','RMSE_m'),('all_abs','AbsRel'),('ssr_A','ssr_A'),('ssr_S','ssr_S'),('msr_A','msr_A'),('msr_S','msr_S')]:assert abs(r[a]-float(row[b]))<.00002
 v=p['valid']&g['normal_mask'];r['coverage']=v.sum()/g['normal_mask'].sum()
 for method in ['baseline','plane','room']:
    _,n,valid=geometry(p['depth'],p['K'].tolist(),method)
    assert np.array_equal(valid,p['valid'])
    if method=='room':np.testing.assert_allclose(n,p['normal'],atol=1e-5)
    err=angle(n[v],g['normal'][v])
    r[method]=err.mean()
    assert abs(r[method]-float(me[method+'_mean']))<.001
 # compare a simple wide-baseline finite difference to the original recipe
 fx,fy,cx,cy=p['K']
 yy,xx=np.indices(z.shape)
 rays=np.stack([(xx-cx)/fx,(yy-cy)/fy,np.ones_like(z)],-1)
 xyz=rays*np.exp(cv2.bilateralFilter(np.log(p['depth']),9,.025,2.5))[...,None]
 for t in (5,16):
    cross=np.cross(xyz[2*t:,t:-t]-xyz[:-2*t,t:-t],xyz[t:-t,2*t:]-xyz[t:-t,:-2*t])
    mask=v[t:-t,t:-t]
    r['span'+str(t)]=angle(cross[mask],g['normal'][t:-t,t:-t][mask]).mean()
    r['room'+str(t)]=angle(p['normal'][t:-t,t:-t][mask],g['normal'][t:-t,t:-t][mask]).mean()
 rows.append(r);print(k,flush=True)
assert len(rows)==18
with open('audit18.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=r.keys());w.writeheader();w.writerows(rows)
 for name in list(r)[1:]:
    a=np.array([x[name] for x in rows]);print(name,a.mean(),np.median(a),a.min(),a.max())
