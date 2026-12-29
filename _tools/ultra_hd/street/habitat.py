"""Build a deterministic habitat field from collision surfaces and the road recipe.
Predictors are downsampled to a per-root compute field by ecology.py. Distances in metres.
"""
from pathlib import Path
import sys
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from vddgi_rooms import extract, load

class Habitat:
    def __init__(self,game,level,origin,size,center,seed):
        self.origin=np.array(origin)
        self.ppm=16
        w,h=np.multiply(size,self.ppm)
        shape=(h,w)
        rng=np.random.default_rng(seed)
        def field(scale):
            return cv2.resize(rng.random((max(2,round(size[1]/scale)),max(2,round(size[0]/scale))),dtype='f'),
                              (w,h),interpolation=cv2.INTER_CUBIC).clip(0,1)
        x,z=np.meshgrid(origin[0]+np.arange(w)/self.ppm,origin[1]+np.arange(h)/self.ppm)
        # Intersect horizontal and upright collision triangles separately. An
        # upper surface over ground is shelter, not a new soil surface.
        vertices,faces=load(extract(game,level))
        inside=np.all((vertices[:,[0,2]]>=self.origin-7)&(vertices[:,[0,2]]<=self.origin+size+7),axis=1)
        tris=vertices[faces[inside[faces].any(1)]]
        n=np.cross(tris[:,1]-tris[:,0],tris[:,2]-tris[:,0])
        upward=np.abs(n[:,1])/np.maximum(1.e-7,np.linalg.norm(n,axis=1))
        ground=np.full(shape,np.inf,'f')
        cover=np.full(shape,-np.inf,'f')
        blockers=np.zeros(shape,np.uint8)
        street=abs(z-center(x))
        # Estimate ground band from large road-facing triangles, excluding roofs.
        local=np.logical_and(upward>.84,np.abs(n[:,1])>1.)
        along=np.abs(tris[:,:,2].mean(1)-center(tris[:,:,0].mean(1)))<1.9
        base=np.median(tris[local&along,:,1])
        if not np.isfinite(base):raise ValueError('no terrain under guide curve')
        coords=np.int32(np.rint((tris[:,:,[0,2]]-self.origin)*self.ppm))
        for j,(tri,pts) in enumerate(zip(tris,coords)):
            lo,hi=tri[:,1].min(),tri[:,1].max()
            if hi<base-2 or lo>base+5:continue
            if upward[j]<.65 and hi-lo>.15 and lo<base+1.1:
                cv2.polylines(blockers,[pts],True,1,2)
            if upward[j]<.7:continue
            x0,z0=pts.min(0).clip(0,[w,h])
            x1,z1=(pts.max(0)+1).clip(0,[w,h])
            if x1<=x0 or z1<=z0:continue
            sl=np.s_[z0:z1,x0:x1]
            area=np.zeros(x[sl].shape,np.uint8)
            cv2.fillConvexPoly(area,pts-(np.int32([x0,z0])),1)
            y=tri[0,1]-((x[sl]-tri[0,0])*n[j,0]+(z[sl]-tri[0,2])*n[j,2])/n[j,1]
            ok=area>0
            np.minimum(ground[sl],y,out=ground[sl],where=ok&(y>base-1.6))
            np.maximum(cover[sl],y,out=cover[sl],where=ok)
        smooth=lambda v,s:cv2.GaussianBlur(v,(0,0),s*self.ppm)
        sat=lambda v:v.clip(0,1)
        soil=np.isfinite(ground)
        ground[~soil]=base
        wall=cv2.distanceTransform(1-blockers,cv2.DIST_L2,5)/self.ppm
        verge=np.exp(-((wall-.48)/.59)**2)
        roof=(cover-ground>1.4)&(wall>.35)
        dz,dx=np.gradient(smooth(ground,.23))
        flat=1-sat((np.hypot(dx,dz)*self.ppm-.28)*2.3)
        depression=smooth(ground,1.1)-smooth(ground,.18)
        wet=sat(.20+depression*3+.46*field(1.26)+.21*verge)
        viable=flat*soil*sat((wall-.10)/.24)*(~roof)
        # Estimate lateral sky obstruction around roof edges.
        self.shade=smooth((cover-ground>1.4).astype('f'),1.55)
        self.moisture=wet
        self.street=street
        self.height=ground
        self.mask=viable
        self.radius=wall
    def index(self,x,z):
        i,j=np.int32(np.rint((np.array([x,z])-self.origin)*self.ppm)).clip(0,np.array(self.height.shape[::-1])-1)
        return j,i
