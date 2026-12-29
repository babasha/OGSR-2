"""Bake Grass 2 pilot transport at rest for the full PC generator, density .2, scale 1.
Input: patched details, its six uncompressed texture atlases and the game's height cache.
Build grass_transport.cpp as a shared library outside the game. No change to the input.
"""
import argparse
import ctypes
import math
import struct
import sys
import zlib
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from level_geometry import chunks

def mixbits(x):
    x &= 0xffffffff
    x ^= (x<<13)&0xffffffff
    x ^= x>>17
    return (x^(x<<5))&0xffffffff

def random01(x):
    return (mixbits(x)&65535)/65535.

def growth(family,x,z):
    a,b=x*1.55,z*1.55
    i,j=math.floor(a),math.floor(b)
    u,v=a-i,b-j
    u,v=u*u*(3-2*u),v*v*(3-2*v)
    seed=i*1777+j*92821
    k=((1-u)*random01(seed)+u*random01(seed+1777))*(1-v)+v*((1-u)*random01(seed+92821)+u*random01(seed+94598))
    if family==1:return .79+.32*k
    if family in (2,3):return 1.09-.3*k
    return .81+.36*k

def candidates(x,z):
    seed=mixbits(((x&65535)<<16 | (z&65535))^0x12071980)
    for j in range(11):
        for i in range(11):
            key=mixbits(seed^(i*7+j*13+(j*11+i)*31))
            def axis(slot,n,salt):
                return float(np.float32(2*slot+np.float32(n/5))+np.float32((random01(key^salt)*2-1)*.2/1.7))
            yield key,axis(x,i,0xc100),axis(z,j,0xc200)

def choose(cell,key):
    weights=cell[:4].astype(float)/255
    total=weights.sum()
    if random01(key^0x19b4)>=min(total,1):return None
    return int(cell[4+min(3,np.searchsorted(weights.cumsum(),random01(key^0xa130)*total,side='right'))])

def load_model(payload):
    shader,name,body=payload.split(b'\0',2)
    flags,lo,hi,n,ni=struct.unpack_from('<IffII',body)
    if flags>>16!=0x4844 or not name.startswith(b'tuft_species_') or n>65535 or ni%3:
        raise ValueError('requires the isolated scanned tuft atlas')
    points=np.frombuffer(body,'<f4',5*n,20).reshape(n,5)
    faces=np.frombuffer(body,'<u2',ni,20+n*20).reshape(-1,3)
    if not ni or faces.max()>=n:raise ValueError('bad detail indices')
    family=flags>>8&127
    if family>=6 or name!=f'tuft_species_{family}'.encode():
        raise ValueError('model does not match its alpha atlas')
    return flags>>8&127,lo,hi,points,faces

def assemble(src,hm,plot):
    _,count,ox,oz,w,h=struct.unpack('<6I',src[0])
    if hm.shape!=(2*h,2*w):raise ValueError('heightmap dimensions')
    models=dict(chunks(src[1]))
    left,top,width,depth=struct.unpack_from('<4i',src[0x5848])
    field=np.frombuffer(src[0x5848],'u1',offset=16).reshape(depth*8,width*8,8)
    px,pz,sx,sz=plot
    if sx<=0 or sz<=0 or any(n%2 for n in plot) or not (left<=px<px+sx<=left+width and top<=pz<pz+sz<=top+depth):
        raise ValueError('plot must follow slot boundaries inside the habitat')
    rows=[];verts=[];tris=[];offset=0
    for x in range(px//2,(px+sx)//2):
        for z in range(pz//2,(pz+sz)//2):
            slot=struct.unpack_from('<Q',src[2],16*((z+oz)*w+x+ox))[0]
            for key,rx,rz in candidates(x,z):
                if not (left<=rx<left+width and top<=rz<top+depth):continue
                obj=choose(field[int((rz-top)*8),int((rx-left)*8)],key)
                if obj is None or obj>=count:continue
                if not models[obj].split(b'\0',2)[1].startswith(b'tuft_species_'):continue
                family,lo,hi,p,f=load_model(models[obj])
                a=math.floor(rx+2*ox-.5);b=math.floor(rz+2*oz-.5)
                y=hm[b:b+2,a:a+2].min()
                base=(slot&4095)*.2-200.
                if abs(y)>=9000:y=base
                if y<base-1:continue
                scale=(.5*lo+(.9*hi-.5*lo)*random01(key^0xd100))*growth(family,rx,rz)
                angle=math.tau*random01(key^0xe100)
                c,s=scale*math.cos(angle),scale*math.sin(angle)
                rot=np.array([[c,0,s],[0,scale,0],[-s,0,c]])
                xyz=p[:,:3]@rot+[rx,y,rz]
                uv=((p[:,3:].view('<u4')&8191)+.5)/8192.
                verts.append(np.c_[xyz,uv,np.full(len(p),family)])
                tris.append(f.astype(np.uint32)+offset)
                code=(round(rx*32)&65535)|((round(rz*32)&65535)<<16)
                rows.append((code,offset,len(p),int.from_bytes(struct.pack('<ee',c,s),'little')))
                offset+=len(p)
    if not rows or len(rows)>4096 or len({r[0] for r in rows})!=len(rows):
        raise ValueError('empty plot, too many roots or root key collision')
    return np.array(sorted(rows),'<u4'),np.concatenate(verts).astype('<f4'),np.concatenate(tris)

def bake(args):
    atlases=[args.details.with_name(f'tuft_species_{i}.dds') for i in range(6)]
    if args.output.resolve() in [p.resolve() for p in (args.details,args.height,args.kernel,*atlases)]:
        raise ValueError('output must differ from all inputs')
    raw=args.details.read_bytes()
    src=dict(chunks(raw))
    if 0x4732 in src:raise ValueError('use the unlit source')
    cache=args.height.read_bytes()
    w,h=struct.unpack_from('<II',cache,16)
    hm=np.frombuffer(cache,'<f4',offset=24).reshape(h,w)
    rows,v,f=assemble(src,hm,args.plot)
    print(len(rows),'roots',len(v),'vertices',len(f),'faces',flush=True)
    sun=np.array(args.sun,'<f4')
    if not np.all(np.isfinite(sun)) or sun[1]<=0:raise ValueError('invalid sun')
    sun/=np.linalg.norm(sun)
    alpha=np.stack([np.memmap(atlas,dtype='u1',
                    mode='r',offset=128,shape=(2048,2048,4))[:,:,3] for atlas in atlases])
    out=np.zeros((len(v),4),'u1')
    fn=ctypes.CDLL(str(args.kernel.resolve())).transport
    fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*5
    if fn(len(v),len(f),*[x.ctypes.data for x in (v,f,alpha,sun,out)]):raise ValueError('invalid volume bounds')
    print('B sky/sun, C sky/sun:',out.mean(0)/255,'MAE:',np.abs(out[:,:2].astype(float)-out[:,2:]).mean(0)/255)
    hdr=struct.pack('<4I3fI',0x31545247,zlib.crc32(src[1]),zlib.crc32(src[0x5848]),len(rows),*sun,len(v))
    body=hdr+rows.tobytes()+out.tobytes()
    body+=bytes(-len(body)%16)
    if len(body)>32<<20:raise ValueError('pilot transport over 32 MiB')
    args.output.write_bytes(raw+struct.pack('<II',0x4732,len(body))+body)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for key in ('details','height','kernel','output'):ap.add_argument(key,type=Path)
    ap.add_argument('--plot',nargs=4,type=int,required=True)
    ap.add_argument('--sun',nargs=3,type=float,required=True)
    bake(ap.parse_args())
