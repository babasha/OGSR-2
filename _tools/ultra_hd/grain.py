"""Check longitudinal fibre direction and render unlit, texture-only inspection cards."""
import numpy as np
from PIL import Image


def validate_grain(triangles, grain, label):
    if grain not in ("u","v"):
        raise ValueError(f"{label}: grain must be u or v")
    data=np.asarray(triangles, dtype=float)
    xyz=data[:,:,:3]
    # Weld split UV corners, then identify individual connected boards.
    points,ids=np.unique(xyz.reshape(-1,3),axis=0,return_inverse=True)
    ids=ids.reshape(-1,3)
    parent=list(range(len(points)))

    def root(i):
        while parent[i]!=i:
            parent[i]=parent[parent[i]]
            i=parent[i]
        return i

    for a,b,c in ids:
        parent[root(a)]=parent[root(b)]=root(c)
    groups={}
    for i,row in enumerate(ids):
        groups.setdefault(root(row[0]),[]).append(i)
    total=bad=0
    for faces in groups.values():
        pts=points[np.unique(ids[faces])]
        _,_,basis=np.linalg.svd(pts-pts.mean(0),full_matrices=False)
        axis=basis[np.ptp(pts@basis.T,axis=0).argmax()]
        delta=data[faces,1:]-data[faces,:1]
        normal=np.cross(delta[:,0,:3],delta[:,1,:3])
        normal/=np.linalg.norm(normal,axis=1,keepdims=True)
        projected=axis-(normal@axis)[:,None]*normal
        length=np.linalg.norm(projected,axis=1)
        # End cuts have no longitudinal direction.
        side=length>0.05
        fibres=np.linalg.solve(delta[:,:,12:14],delta[:,:,:3])[:,int(grain=="v")]
        cos=np.abs(np.sum(projected*fibres,axis=1))/np.maximum(1e-12,length*np.linalg.norm(fibres,axis=1))
        total+=int(side.sum())
        bad+=int(np.count_nonzero(side & (cos<0.70710678)))
    if bad:
        raise ValueError(f"{label}: cross-grain triangles {bad}/{total}")
    return total


def card(geo, textures, output):
    # CPU orthographic raster. No GPU context, lighting preset or game assets modified.
    n=900
    rgb=np.full((n,n,3),128,dtype=np.uint8)
    depth=np.full((n,n),-np.inf)
    eye=np.array([.52,.43,-1.])
    eye/=np.linalg.norm(eye)
    right=np.cross(eye,[0,1,0])
    right/=np.linalg.norm(right)
    axes=np.stack((right,np.cross(eye,right),eye),axis=1)
    allpts=np.concatenate([v[:,:3] for v,*_ in geo])@axes
    scale=(n-60)/np.ptp(allpts[:,:2],axis=0).max()
    centre=(allpts.max(0)+allpts.min(0))*.5
    for v,f,tex,_ in geo:
        with Image.open(textures/(tex+".dds")) as im:
            image=np.asarray(im.convert("RGB"))
        screen=(v[:,:3]@axes-centre)*scale+[n/2,n/2,0]
        for tri in f:
            a,b,c=screen[tri]
            x0,y0=np.floor(np.minimum(np.minimum(a,b),c)[:2]).astype(int)
            x1,y1=np.ceil(np.maximum(np.maximum(a,b),c)[:2]).astype(int)
            e=np.array([b-a,c-a])[:,:2]
            if abs(np.linalg.det(e))<1e-7:
                continue
            y,x=np.mgrid[y0:y1,x0:x1]
            s,t=((np.column_stack((x.ravel(),y.ravel()))-a[:2])@np.linalg.inv(e)).T
            z=a[2]+s*(b[2]-a[2])+t*(c[2]-a[2])
            keep=(s>=-1e-6)&(t>=-1e-6)&(s+t<=1.000001)&(z>depth[y,x].ravel())
            xx,yy=x.ravel()[keep],y.ravel()[keep]
            depth[yy,xx]=z[keep]
            u,w=(np.stack((1-s[keep]-t[keep],s[keep],t[keep]),axis=1)@v[tri,12:14]).T%1
            rgb[yy,xx]=image[(w*image.shape[0]).astype(int)%image.shape[0],(u*image.shape[1]).astype(int)%image.shape[1]]
    output.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(rgb).save(output)
