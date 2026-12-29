"""Decoration only. No navigation or collision updates."""
from pathlib import Path
import sys
import math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import mesh

def sampler(path):
    # Index the final visual triangles by 50 cm bins. Place loose stones on
    # these planes, not on the old heightfield above the new ruts.
    import struct
    data=path.read_bytes()
    grid={}
    start=8
    for _ in range(struct.unpack_from('<I',data,4)[0]):
        _,_,nv,ni=struct.unpack_from('<IQII',data,start)
        start+=20
        pos=np.ndarray((nv,3),'<f4',data,start,(32,4))
        start+=32*nv
        ix=np.frombuffer(data,'<u2',ni,start)
        start+=ni*2
        tris=pos[ix].reshape(-1,3,3)
        tri=tris[(abs(tris[:,:,0].mean(1)+198)<16)&(abs(tris[:,:,2].mean(1)+145)<5)]
        bounds=np.floor(tri[:,:,[0,2]]*2).astype(int)
        for f,(x,z),(X,Z) in zip(tri,bounds.min(1),bounds.max(1)):
            for i in range(x,X+1):
                for j in range(z,Z+1):
                    grid.setdefault((i,j),[]).append(f)
    def at(x,z):
        for a,b,c in grid.get((math.floor(x*2),math.floor(z*2)),[]):
            u,v=b-a,c-a
            area=u[0]*v[2]-u[2]*v[0]
            if abs(area)<1e-9:continue
            i=((x-float(a[0]))*v[2]-(z-float(a[2]))*v[0])/area
            j=((z-float(a[2]))*u[0]-(x-float(a[0]))*u[2])/area
            if min(i,j,1-i-j)>=-1e-5:return float(a[1]+i*u[1]+j*v[1])
        return None
    return at

def build(env,out,guide,folder,dds):
    rng=np.random.default_rng(450)
    def ground(x,z):
        j,i=env.index(x,z)
        return np.array([x,np.median(env.height[j-1:j+2,i-1:i+2]),z])
    for x,z,dx,dz,width,height in [
        (-203.4,-140.2,1.83,-.42,.177,.05),
        (-203.1,-139.9,1.46,-.48,.144,.07),
        (-202.7,-140.62,1.17,.86,.11,.12)]:
        a=ground(x,z)
        b=ground(x+dx,z+dz)
        a[1]+=height*.37
        b[1]+=height*.44
        mesh.beam('oak',a,b,width,height,.006)
    import scans
    for name,key in [('rock_moss_set_01','verge_moss'),('namaqualand_stones_01','street_mineral')]:
        rgb=scans.texture(folder,name).astype(float)
        rgb=.73*rgb+.27*rgb.mean(2,keepdims=True)
        rgb*=np.array([.55,.57,.51])
        dds(out/('textures/cordon_hd/'+key+'.dds'),np.uint8(np.dstack([rgb,np.full(rgb.shape[:2],255)])))

    def reduce(name,index,cells):
        p,uv,n,tri=scans.read(folder,name,index)
        # Cluster only within a small neighbourhood. Keep one real wedge for
        # each cell so the UVs on tiny gravel still sample the original scan.
        size=np.ptp(p,axis=0).max()
        p/=size
        _,ids,lookup=np.unique(np.floor(p*cells),axis=0,return_index=True,return_inverse=True)
        t=lookup.reshape(-1)[tri]
        t=t[(t[:,0]!=t[:,1])&(t[:,1]!=t[:,2])&(t[:,0]!=t[:,2])]
        _,unique=np.unique(np.sort(t,axis=1),axis=0,return_index=True)
        return p[ids],uv[ids],n[ids],t[unique]

    def lay(key,model,at,width,angle):
        p,uv,n,t=model
        c,s=math.cos(angle),math.sin(angle)
        rot=np.array([[c,0,s],[0,1,0],[-s,0,c]])
        vs,fs=mesh.M.setdefault(key,([],[]))
        fs.extend(t+len(vs))
        pos=p@rot*width+at
        pos[:,1]-=width*(.18 if key=="moss" else .115)
        vs.extend(np.c_[pos,n@rot,uv])
    c=ground(-203.99,-138.68)
    lay('moss',scans.read(folder,'rock_moss_set_01',2),c,.32,.76)
    stones=[reduce('namaqualand_stones_01',i,3.5) for i in range(5)]
    y_at=sampler(out/'levels/l01_escape/level.street.mesh')
    for _ in range(165):
        x0=rng.uniform(-209,-186)
        ridge=rng.choice([.49,1.32,2.05,2.38])
        z0=guide(x0)+rng.choice([-1,1])*ridge+rng.normal(0,.115)
        for k in range(rng.integers(3,10)):
            x,z=rng.normal([x0,z0],.14)
            y=y_at(x,z)
            if y is None:continue
            root=np.array([x,y-.007,z])
            if k==0 and rng.random()<.28:
                angle=rng.uniform(0,math.tau)
                delta=np.array([math.cos(angle),0,math.sin(angle)])*.052
                prev=root
                for i in range(4):
                    end=prev+delta+rng.normal(0,.009,3)
                    ht=y_at(end[0],end[2])
                    if ht is None:break
                    end[1]=ht+.005
                    mesh.beam('oak',prev,end,.013-.002*i,sides=4)
                    prev=end
                continue
            width=.015+.085*rng.random()**1.4
            lay('rock',stones[rng.integers(5)],[x,y,z],width,rng.uniform(0,math.tau))
    path=out/'meshes/cordon_hd/street_verge.ogf'
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix('.ogf.build')
    origin=mesh.save(tmp,{'oak':'hd_pbr/tsawn','rock':'cordon_hd/street_mineral','moss':'cordon_hd/verge_moss'},{})
    tmp.replace(path)
    level=out/'levels/l01_escape'
    base=(level/'level.hddecor').read_bytes()
    manifest=r"""
[street_verge]
mode = ADD
category = props
lod_group = exterior
mesh = cordon_hd\street_verge
position = {}
cast_shadow = true
ray_tracing = true
""".format(','.join(map(str,origin)))
    (level/'level.street.hddecor').write_bytes(base+manifest.encode())
