import tempfile
from run import geometry, retinex, read_rgb, np, Path
import h5py

for x in [np.zeros((24,32,3),'f'),np.random.default_rng(8).random((48,64,3),dtype='f')]:
    for method,a,s in retinex(x):
        np.testing.assert_allclose(a*s[...,None],x,atol=2e-6)
        print(method,'max reconstruction error',abs(a*s[...,None]-x).max())
K = [150,150,60,40]
v,u = np.indices((81,121),dtype='f')
z = np.full_like(u,2)
xyz,n,m = geometry(z,K)
np.testing.assert_allclose(xyz[40,60],[0,0,2])
np.testing.assert_allclose(xyz[40,90],[.4,0,2],atol=1e-6)
assert (n[m,2]<-.99999).all()
z[:,60:] = 4
assert not geometry(z,K)[2][:,59:61].any()
z = 2/(1-.25*(u-60)/150)
xyz,n,m = geometry(z,K)
ref = np.array([.25,0,-1])/np.hypot(.25,1)
err = np.degrees(np.arccos(np.clip(n[6:-6,6:-6]@ref,-1,1)))
print('tilted plane max angular error in degrees',err.max())
assert err.max()<.1
with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
    path = Path(d)/'frame.0000.color.hdf5'
    with h5py.File(path,'w') as f:
        f['dataset'] = x
    assert read_rgb(path).shape==x.shape
print('PASS')
