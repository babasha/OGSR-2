"""Adapt the original terrain leaves, retaining UVs, lightmap and shared seams."""
import sys, struct, math
from pathlib import Path
from collections import Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from level_geometry import chunks,pools
from surface_mask import digest

def donors(level):
    root=dict(chunks(memoryview((level/'level').read_bytes())))
    shaders=bytes(root[2][4:]).decode('cp1251').split('\0')
    geom=dict(chunks(memoryview((level/'level.geom').read_bytes())))
    vb,ib=pools(geom[9],True),pools(geom[10],False)
    for ordinal,vis in chunks(root[3]):
        node=dict(chunks(vis))
        if 21 not in node or node[1][1]!=0:continue
        name=shaders[struct.unpack_from('<H',node[1],2)[0]].partition('/')[2].split(',')[0]
        if name!='terrain\\terrain_escape':continue
        vi,base,n,ii,start,count=struct.unpack('<6I',node[21])
        stride,pool=vb[vi]
        assert stride==32
        raw=pool[base*32:(base+n)*32]
        ix=ib[ii][1][start*2:(start+count)*2]
        pos=np.ndarray((n,3),'<f4',raw,strides=(32,4))
        if (pos.max(0)<[-214,-24,-152]).any() or (pos.min(0)>[-182,-15,-139]).any():continue
        yield ordinal,raw,ix,np.frombuffer(ix,'<u2').reshape(-1,3).tolist()

def edges(faces):
    for a,b,c in faces:
        yield a,b
        yield b,c
        yield c,a

def rows(raw):
    for row in struct.iter_unpack('<3f12B4h',raw):
        v=list(row)
        for i in range(2):v[15+i]+=v[10+4*i]/256
        yield v

def refine(raw,faces,seams,field,locked):
    verts=list(rows(raw))
    def key(a,b):return tuple(sorted((tuple(verts[a][:3]),tuple(verts[b][:3]))))
    def midpoint(a,b):
        if a>b:a,b=b,a
        if (a,b) in lookup:return lookup[a,b]
        x,y,z=verts[a][:3];X,Y,Z=verts[b][:3]
        if max(x,X)<-213 or min(x,X)>-183 or max(z,Z)<-150 or min(z,Z)>-141:return None
        if (x-X)**2+(z-Z)**2<.103**2:return None
        edge=key(a,b)

        v=[(l+r)*.5 for l,r in zip(verts[a],verts[b])]
        m=len(verts)
        verts.append(v);lookup[a,b]=m
        if seams[edge]==1:
            seams[key(a,m)]=seams[key(b,m)]=1
            locked.add(tuple(v[:3]))
        return m
    lookup={}
    pending=list(faces);out=[]
    while pending:
        a,b,c=pending.pop()
        sides=[(a,b,c),(b,c,a),(c,a,b)]
        def length(t):
            i,j,_=t
            return (verts[i][0]-verts[j][0])**2+(verts[i][2]-verts[j][2])**2
        i,j,k=max(sides,key=length)
        m=midpoint(i,j)
        if m is None:out.append((a,b,c))
        else:pending.extend(((i,m,k),(m,j,k)))
        if len(verts)>=65535:raise ValueError('terrain vertex limit')
    v=np.array(verts)
    x,y,z=v[:,:3].T
    def height(x,z):
        u=np.int32((x+214)*128).clip(0,4095)
        t=np.int32((z+154)*128).clip(0,2047)
        return field[t,u]
    delta=height(x,z)
    for i in range(len(verts)):
        if tuple(verts[i][:3]) in locked:delta[i]=0
    v[:,1]+=delta
    n=v[:,[5,4,3]]/127.5-1
    n[:,0]-=(height(x+.054,z)-height(x-.054,z))/.108
    n[:,2]-=(height(x,z+.054)-height(x,z-.054))/.108
    v[:,[5,4,3]]=(1+n/np.linalg.norm(n,axis=1)[:,None])*127.5
    for i in range(2):
        packed=np.rint(v[:,15+i]*256)
        v[:,10+4*i]=packed%256
        v[:,15+i]=packed//256
    print(len(verts),len(out),float(delta.min()),float(delta.max()))
    assert abs(delta).max()<.08
    vb=b''.join(struct.pack('<3f12B4h',*p[:3],*map(round,p[3:])) for p in v)
    return vb,np.array(out,'<u2').tobytes()

def build(level,path,field):
    parts=list(donors(level));seams=Counter()
    for _,raw,_,faces in parts:
        vs=list(rows(raw))
        seams.update(tuple(sorted((tuple(vs[a][:3]),tuple(vs[b][:3])))) for a,b in edges(faces))
    locked={v for k,c in seams.items() if c==1 for v in k}
    result=bytearray(struct.pack('<4sI',b'STR1',len(parts)))
    for id,raw,ix,faces in parts:
        vb,ib=refine(raw,faces,seams,field,locked)
        result.extend(struct.pack('<IQII',id,digest(raw,ix),len(vb)//32,len(ib)//2))
        result.extend(vb);result.extend(ib)
    path.write_bytes(result)
