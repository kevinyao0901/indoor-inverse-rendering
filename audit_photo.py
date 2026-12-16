from run import *
import csv
rows=[]
def si(x,y):
    x=x.astype('d');y=y.astype('d')
    return np.mean((x*np.sum(x*y)/np.sum(x*x)-y)**2)
for f in sorted(Path('handoff18/pred').glob('*.npz')):
 with np.load(f) as file:p=dict(file)
 with np.load(f.parent.parent/'gt'/f.name) as file:g=dict(file)
 m=g['depth_mask']&np.isfinite(g['albedo']).all(-1)&np.isfinite(g['shading']).all(-1)
 mask=g['photo_mask']
 r=dict(id=f.stem,valid=m.mean(),zero=(m&~mask).mean())
 Y=np.array([.2126,.7152,.0722],'f')
 z=g['shading']@Y
 for name in ('ssr','msr'):
    r[name+'_A']=si(p[name+'_albedo'][m],g['albedo'][m])
    r[name+'_S']=si(p[name+'_shading'][m],z[m])
 for sig in (10,160):
    s=cv2.GaussianBlur(p['rgb']@Y,(0,0),sig)
    r['s%d_A'%sig]=si(p['rgb'][mask]/np.maximum(s[mask,None],1e-6),g['albedo'][mask])
    r['s%d_S'%sig]=si(s[mask],z[mask])
 rows.append(r)
with open('audit_photo.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=r.keys());w.writeheader();w.writerows(rows)
print(rows[14])
for k in list(r)[1:]:print(k,np.mean([a[k] for a in rows]))
for k in ['A','S']:print(k,sum(a['msr_'+k]<a['ssr_'+k] for a in rows))
