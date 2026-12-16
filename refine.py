"""Multi-scale inverse-depth plane fitting, optionally regularized by room axes."""
import cv2
import numpy as np


def unit(a):
    return a / np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-10)


def planes(z,K,valid,original,radius=24,projection=None):
    # For a plane, 1/Z is affine in pixel coordinates. Fit over square windows.
    fx,fy,cx,cy=K
    y,x=np.indices(z.shape,dtype='f')
    d=1/np.maximum(z,1e-6)
    # For a projective ray T[u,v,1], ray_z / Z is affine on a plane.
    if projection is not None:
        inv = np.linalg.inv(projection)
        d = (d*(projection[2,0]*x+projection[2,1]*y+projection[2,2])).astype('f')
    total=np.zeros_like(original)
    weight=np.zeros_like(z)
    for r in sorted(set([max(2,radius//3),radius,2*radius])):
        if 2*r+1>min(z.shape):continue
        k=2*r+1
        one=np.full(k,1/k,'f')
        deriv=np.arange(-r,r+1,dtype='f')
        var=r*(r+1)/3
        deriv/=k*var
        mx=cv2.sepFilter2D(d,-1,deriv,one)
        my=cv2.sepFilter2D(d,-1,one,deriv)
        avg=cv2.blur(d,(k,k))
        err2=np.maximum(cv2.blur(d*d,(k,k))-avg**2-var*(mx**2+my**2),0)
        # Vote from the centre and four overlapping windows. Reject depth jumps.
        conf=(r/radius)**1.25/(1+err2/(.012*avg)**2)**2
        conf[:r]=conf[-r:]=0
        conf[:,:r]=conf[:,-r:]=0
        n=unit(np.stack((-fx*mx,-fy*my,(x-cx)*mx+(y-cy)*my-avg),axis=-1))
        if projection is not None:
            coeff = np.stack((mx,my,avg-x*mx-y*my),axis=-1)
            n = unit(-coeff @ inv).astype('f')
        t=round(.8*r)
        for i,j in ((0,0),(t,t),(t,-t),(-t,t),(-t,-t)):
            def shift(a):return np.roll(a,(i,j),axis=(0,1))
            delta=(shift(avg+j*mx+i*my)-d)/d
            w=shift(conf)/(1+(delta/.018)**2)**2
            total+=shift(n)*w[...,None]
            weight+=w
    out=unit(total)
    out[weight<1e-6]=original[weight<1e-6]
    out[~valid]=0
    return out


def room_axes(n,valid,strength=.85):
    # Estimate orthogonal directions from predictions alone via weighted Procrustes.
    sample=n[::6,::6][valid[::6,::6]]
    if len(sample)<100:return n
    axes=np.eye(3,dtype='f')
    for _ in range(18):
        scores=sample@axes.T
        ids=np.argmax(abs(scores),axis=1)
        peak=scores[np.arange(len(ids)),ids]
        votes=np.eye(3,dtype='f')[ids]*((peak**8)*np.sign(peak))[:,None]
        if np.min(np.sum(abs(votes),axis=0))<.005*len(sample):return n
        u,_,vt=np.linalg.svd(votes.T@sample)
        axes=u@vt
    scores=n@axes.T
    idx=np.argmax(abs(scores),axis=2)
    peak=np.take_along_axis(scores,idx[...,None],axis=2)
    target=axes[idx]*np.sign(peak)
    w=strength*np.clip((abs(peak)-.78)/.14,0,1)
    result=unit(n*(1-w)+target*w)
    result[~valid]=0
    return result
