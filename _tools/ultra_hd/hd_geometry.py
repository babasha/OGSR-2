"""Geometry, mask and cost checks shared by the Blender batch exporter and tests."""
from pathlib import Path
from struct import pack, unpack_from
import numpy as np
from refuge_rt import chunks, pack as stream

MASK = 0x31534448


def check(ok, message):
    if not ok:
        raise ValueError(message)


def header(pos, kind):
    lo, hi = pos.min(0), pos.max(0)
    return pack("<BBH10f", 4, kind, 0, *lo, *hi, *((lo+hi)/2), np.linalg.norm(hi-lo)/2)


def validate(v, faces, density, resolution, tolerance=.3):
    check(len(faces) and len(v) <= 65536 and np.isfinite(v).all(), "empty, excessive or non-finite vertices")
    check(faces.min()>=0 and faces.max()<len(v), "index out of bounds")
    w = v[faces]
    u, t = w[:,1]-w[:,0], w[:,2]-w[:,0]
    area = np.linalg.norm(np.cross(u[:,:3],t[:,:3]), axis=1)
    check((area>1e-10).all(), "zero-area triangle")
    frame = v[:,3:12].reshape(-1,3,3)
    check(np.max(abs(frame @ frame.transpose(0,2,1)-np.eye(3)))<.025, "normals or tangent basis")
    tex = abs(u[:,12]*t[:,13]-t[:,12]*u[:,13])
    check((tex>1e-10).all() and np.max(np.ptp(v[:,12:14],axis=0))<32, "degenerate UV or UV range")
    d = np.sqrt(tex*np.prod(resolution)/area)
    check(density>0 and 0<=tolerance<1 and np.max(abs(d/density-1))<=tolerance,
          f"texel density {d.min():.1f}..{d.max():.1f} vs {density} px/m")
    return d


def masks(v, faces, support):
    # Signed convexity at the welded position, retaining separate UV corners.
    pos, ids = np.unique(v[:,:3], axis=0, return_inverse=True)
    ids = ids.ravel()
    n = np.zeros_like(pos)
    np.add.at(n, ids, v[:,3:6])
    n /= np.maximum(np.linalg.norm(n,axis=1,keepdims=True),1e-10)
    edges = np.concatenate([faces[:,[i,(i+1)%3]] for i in range(3)])
    welded = ids[edges]
    a,b = np.concatenate((welded,welded[:,::-1])).T
    d = pos[a]-pos[b]
    dot = (n[a]*d).sum(1)/np.maximum(1e-10,np.linalg.norm(d,axis=1))
    ridge, pit = np.zeros(len(pos)),np.zeros(len(pos))
    np.maximum.at(ridge,a,dot)
    np.maximum.at(pit,a,-dot)
    height = np.maximum(0,pos[:,1]-support)
    soil = np.exp(-height/.12)
    streak = (1-abs(n[:,1]))*np.clip(.25+pit*2+height*.1,0,1)
    weights = np.column_stack((ridge*2,pit*2,soil,streak))[ids]
    # No displacement across chart seams, free borders or support points.
    unique,counts=np.unique(np.sort(edges,axis=1),axis=0,return_counts=True)
    seam=np.bincount(ids)[ids]>1
    seam[unique[counts!=2].ravel()] = True
    seam |= height[ids]<.003
    return weights.clip(0,1),seam


def height_weights(seam, value):
    w = np.broadcast_to(np.asarray(value,dtype=float),seam.shape)
    check(np.isfinite(w).all() and (w>=0).all() and (w<=1).all(), "height weights")
    check(not w[seam].any(), "nonzero height at seam or contact")
    return np.rint(w*255).astype('u1')


def shape_bytes(weights):
    return (np.rint((1-weights)*15).astype('u4') @ np.array([1,16,256,4096],dtype='u4')).astype('<u2').tobytes()


def leaf(v, faces, texture, shape):
    check(0<len(v)<=65536, "vertex count")
    records=v[:,[0,1,2,3,4,5,12,13]].astype('<f4')
    parts=[(1,header(v[:,:3],0)),(2,texture.replace('/', chr(92)).encode('ascii')+b'\0default\0'),
           (3,pack('<II',0x112,len(v))+records.tobytes()),
           (4,pack('<I',faces.size)+faces.astype('<u2').tobytes())]
    if shape is not None:
        parts.append((MASK,shape_bytes(shape)))
    return stream(parts)


def model(parts, proxy=False):
    xyz=[]; leaves=[]
    for v,f,tex,w in parts:
        if proxy:
            used, remap=np.unique(f.ravel(),return_inverse=True)
            v,f=v[used],remap.reshape(-1,3)
            if w is not None:
                w=w[used]
        leaves.append(leaf(v,f,tex,w))
        xyz.append(v[:,:3])
    return stream([(1,header(np.concatenate(xyz),1)),(9,stream(enumerate(leaves)))])


def author(raw, spec):
    check(spec.get('scale_m')==1, "scale_m must be 1")
    out, weights = [], bytearray()
    for material, triangles in sorted(raw.items()):
        mat = spec['materials'][material]
        data = np.array(triangles,dtype=float).reshape(-1,14)
        v,ids = np.unique(data,axis=0,return_inverse=True)
        faces=ids.reshape(-1,3)
        validate(v,faces,mat['density'],mat['size'],mat.get('tolerance',.3))
        w,seam=masks(v,faces,0.)
        weights.extend(height_weights(seam,mat.get('weights',(~seam).astype(float))).tobytes())
        out.append((v,faces,mat['texture'],w if spec.get('shape',True) else None))
    check(out,"empty model")
    pos=np.concatenate([q[0][:,:3] for q in out])
    anchor=spec.get('pivot',[0,0,0])
    check(abs(pos[:,1].min()-anchor[1])<.001 and
          np.all(pos.min(0)<=np.array(anchor)+.001) and np.all(pos.max(0)>=np.array(anchor)-.001),
          "support pivot outside footprint or above floor")
    return out,bytes(weights)


def limits(triangles, placements, house, max_item, max_house):
    check(0<triangles<=min(131072,max_item), "model triangle limit")
    check(0<=placements<=16384,"RT placement limit")
    check(house<=max_house,"house triangle limit")


def discrepancy(bounds, physics):
    d=np.abs(np.asarray(bounds).reshape(2,3)-np.asarray(physics).reshape(2,3))
    check(np.isfinite(d).all(),"physics reference")
    return [(int(i),int(j),round(100*float(d[i,j]),4)) for i,j in zip(*np.where(d>.0300001))]


def physics_errors(vertices, triangles):
    """One-sided Euclidean distance to the original local collision mesh, in metres."""
    tri=np.asarray(triangles,dtype=float)
    check(tri.ndim==3 and tri.shape[1:]==(3,3) and len(tri) and np.isfinite(tri).all(),
          "expected non-empty collision triangles")
    errors=[]
    for start in range(0,len(vertices),128):
        pts=vertices[start:start+128,None,:].astype(float)
        best=np.full(len(pts),np.inf)
        for j in range(0,len(tri),512):
            block=tri[j:j+512]
            a,b,c=block.transpose(1,0,2)
            n=np.cross(b-a,c-a)
            dot=lambda x,y: (x*y).sum(-1)
            n2=dot(n,n)
            check((n2>1e-20).all(),"zero collision normal")
            inside=np.ones((len(pts),len(block)),dtype=bool)
            for x,y in ((a,b),(b,c),(c,a)):
                edge=y-x
                v=pts-x
                inside &= dot(v,np.cross(n,edge))>=0
                u=np.clip(dot(v,edge)/dot(edge,edge),0,1)
                diff=v-u[:,:,None]*edge
                best=np.minimum(best,dot(diff,diff).min(1))
            sq=dot(pts-a,n)**2/n2
            best=np.minimum(best,np.where(inside,sq,np.inf).min(1))
        errors.extend((start+int(i),round(float(np.sqrt(best[i])*100),4))
                      for i in np.flatnonzero(best>.0300001**2))
    return errors
