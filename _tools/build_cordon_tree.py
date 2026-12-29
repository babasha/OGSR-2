"""Single Cordon tree by the red house. Build loose overrides in a NEW directory.

python _tools/build_cordon_tree.py extracted_dir trees_bark_a_02.dds output_dir
Use stock level and level.geom from levels/l01_escape, and the stock bark DDS.
HDT1 requires the matching Vulkan renderer and tree_cull.comp.spv.
r_hd_lods 1 selects near (<9 m), middle (<25 m), far (<60 m), then stock
by horizontal distance to the trunk. r_hd_lods 0 uses stock at all ranges.
Keep window 0 intact: CPU shadows, RT and the inactive option share it.
Requires Python 3, numpy and Pillow. Only install the two resulting files together.
Do not overlay an unrelated modified level. Remove both overrides to use the archive.
"""
import argparse
from hashlib import sha256
from pathlib import Path
import struct as st

import numpy as np
from PIL import Image, ImageFilter

HASHES = (
    '37e33ec381f93b3969a56c504d0fe341b5218be2724bd8da6dce5a12afa610fb',
    'c0f6a837489685c9919ed60b01b744871976ce95559ccc0eb5c20eb2d93cdba1',
)
UP = np.array([0., 1., 0.])


def chunks(data):
    pos = 0
    while pos < len(data):
        key, size = st.unpack_from('<II', data, pos)
        pos += 8
        yield key, data[pos:pos+size]
        pos += size


def pack(parts):
    return b''.join(st.pack('<II', key, len(val)) + val for key, val in parts.items())


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1.e-10)


def weld_mean(p, data):
    _, inv = np.unique(p.round(5), axis=0, return_inverse=True)
    inv = inv.ravel()
    sums = np.zeros((inv.max()+1, data.shape[1]))
    np.add.at(sums, inv, data)
    return (sums / np.bincount(inv)[:, None])[inv]


def refine(mesh, steps, texture, scale, limits=()):
    p, uv, normals, tri = mesh
    # Average only geometric quantities across split UV seams.
    normals = unit(weld_mean(p, normals))
    for step in range(steps):
        edges = np.sort(tri[:, [[0,1],[1,2],[2,0]]], axis=2).reshape(-1,2)
        edges, inv = np.unique(edges, axis=0, return_inverse=True)
        a, b = edges.T
        delta = p[b]-p[a]
        na, nb = normals[a], normals[b]
        bend = ((nb*delta).sum(1)[:,None]*nb - (na*delta).sum(1)[:,None]*na)*.125
        bend *= np.clip((na*nb).sum(1)[:,None]*2, 0, 1)
        bend /= np.maximum(1, np.linalg.norm(bend, axis=1)[:,None]/(.046/(2**step)))
        x,y,z = tri.T
        i,j,k = (inv.reshape(-1,3)+len(p)).T
        tri = np.vstack([np.c_[x,i,k],np.c_[i,y,j],np.c_[k,j,z],np.c_[i,j,k]])
        p = np.vstack([p,(p[a]+p[b])*.5+bend])
        uv = np.vstack([uv,(uv[a]+uv[b])*.5])
        normals = np.vstack([normals,unit(na+nb)])
    for limit in limits:
        # Extra resolution at eye level. Split edges by position so shared
        # edges across UV islands and the transition keep matching samples.
        edges = np.sort(tri[:, [[0,1],[1,2],[2,0]]],axis=2).reshape(-1,2)
        edges, inv = np.unique(edges,axis=0,return_inverse=True)
        cut = p[edges,1].max(1) < limit
        mid = np.where(cut,len(p)+np.cumsum(cut)-1,-1)[inv.reshape(-1,3)]
        a,b = edges[cut].T
        delta = p[b]-p[a]
        na,nb = normals[a],normals[b]
        bend = ((nb*delta).sum(1)[:,None]*nb-(na*delta).sum(1)[:,None]*na)*.125
        bend *= np.clip((na*nb).sum(1)[:,None]*2,0,1)
        p = np.vstack([p,(p[a]+p[b])*.5+np.clip(bend,-.006,.006)])
        uv = np.vstack([uv,(uv[a]+uv[b])*.5])
        normals = np.vstack([normals,unit(normals[a]+normals[b])])
        result = []
        for (a,b,c),(ab,bc,ca) in zip(tri,mid):
            if ab<0 and bc<0 and ca<0:
                result.append((a,b,c))
            elif min(ab,bc,ca)>=0:
                result.extend([(a,ab,ca),(ab,b,bc),(bc,c,ca),(ca,ab,bc)])
            else:
                while ab<0 or ca>=0:
                    a,b,c,ab,bc,ca = b,c,a,bc,ca,ab
                result.append((a,ab,c))
                if bc<0:
                    result.append((ab,b,c))
                else:
                    result.extend([(ab,b,bc),(bc,c,ab)])
        tri = np.array(result)
    # Band-limited bark height with subtle vertical fluting between furrows.
    h,w = texture.shape
    u,v = (uv*[w,h]).T
    value = texture[np.floor(v).astype(int)%h,np.floor(u).astype(int)%w]
    x,y,z = p.T
    flutes = np.sin(x*48 + z*31 + 1.5*np.sin(y*3+x*7))*np.sin(z*19-y*2)
    relief = (value*.76+flutes*.24)*scale
    relief *= np.clip((12-y)/10, .18, 1.)
    p = weld_mean(p, p + normals*relief[:,None])
    return p,uv,normals,tri


class Mesh:
    def __init__(self, tier=0):
        self.tier = tier
        self.count = 0
        self.vertices = []
        self.tris = []

    def grid(self, pos, uv, normal, double=False):
        height,width = pos.shape[:2]
        self.vertices.append(np.concatenate([pos,uv,normal],axis=2).reshape(-1,8))
        start = self.count
        self.count += height*width
        for j in range(height-1):
            for i in range(width-1):
                a = start+j*width+i
                b = a+width
                self.tris.extend([(a,b,a+1),(b,b+1,a+1)])
                if double:
                    self.tris.extend([(a,a+1,b),(b,a+1,b+1)])


    def arrays(self):
        v = np.vstack(self.vertices)
        return v[:,:3],v[:,3:5],v[:,5:],np.array(self.tris)


def limb(wood, spine, radii, sides):
    axis = unit(np.gradient(spine,axis=0))
    right = unit(np.cross(axis, np.eye(3)[np.argmin(abs(axis[0]))]))
    front = np.cross(axis,right)
    angle = np.linspace(0,2*np.pi,sides+1)[None,:,None]
    normals = right[:,None]*np.cos(angle)+front[:,None]*np.sin(angle)
    pos = spine[:,None]+radii[:,None,None]*normals
    uv = np.zeros(pos.shape[:2]+(2,))
    uv[:,:,0] = np.linspace(0,1,sides+1)
    uv[:,:,1] = np.linalg.norm(spine-spine[0],axis=1)[:,None]*.6
    # Grid winding follows longitudinal then circumferential direction.
    wood.grid(pos[:,::-1],uv[:,::-1],normals[:,::-1])


def spray(leaves, root, tip, lateral, roll):
    # Bend the two axes of each alpha-tested branch around its diagonal stem.
    axis = tip-root
    width = np.linalg.norm(axis)
    a = unit(np.cross(axis,lateral))
    b = unit(np.cross(a,axis))
    side = (b*np.cos(roll)+a*np.sin(roll))*width*1.06
    normal = unit(np.cross(axis,side))
    samples = np.linspace(0,1,3 if leaves.tier < 2 else 2)
    u,v = np.meshgrid(samples,samples)
    t = ((u+v)/2)[:,:,None]
    s = ((u-v)/2)[:,:,None]
    pos = root+t*axis+s*side
    pos += width*(.34*s*s+.065*np.sin(4*t)+.10*t*s)*normal
    pos -= width*.12*(t*t+s*s)*UP
    uv = np.stack([u,1-v],axis=2)*.998+.001
    n = unit(np.cross(np.gradient(pos,axis=0),np.gradient(pos,axis=1)))
    leaves.grid(pos,uv,n,True)


def shoot(wood, leaves, base, direction, side, low, rng):
    """A terminal twig carrying alternating folded leaf blades, close to camera."""
    samples = ([(60,7),(74,47),(114,64),(23,73),(39,93),(16,107)] if low else
               [(83,4),(71,31),(75,46),(45,55),(87,63),(95,79)])
    size = .72 if low else 1.
    axis = unit(direction+.22*side)
    across = unit(np.cross(axis,side))
    twig = np.array([base,base+.17*size*axis,base+.33*size*axis-.055*size*UP])
    limb(wood,twig,size*np.array([.006,.004,.001]),5)
    for i in range(7):
        t = i/6
        root = (twig[0]*(1-2*t)+twig[1]*2*t if t<.5 else
                twig[1]*(2-2*t)+twig[2]*(2*t-1))
        s = (-1)**i
        fwd = unit(.57*axis+s*across+.38*np.sin(i)*side-rng.uniform(.08,.8)*UP)
        lateral = unit(np.cross(fwd,UP+.38*axis))
        length = rng.uniform(.086,.157)*size
        tilt = unit(np.cross(fwd,lateral))
        center = root+length*(.44*fwd+.10*tilt)
        tip = root+length*(fwd-.11*UP)
        uv = (np.array(samples[rng.integers(len(samples))])+.5)/128.
        for sign in [-1,1]:
            edge = root+length*(.36*fwd+.32*sign*lateral)
            baseidx = leaves.count
            leaves.vertices.append(np.c_[np.array([root,edge,center,tip]),
                uv+np.array([[-.003,0],[0,sign*.003],[0,0],[.003,0]]),
                np.tile(tilt,(4,1))])
            leaves.count += 4
            for tri in ((0,1,2),(2,1,3)):
                face = tuple(baseidx+j for j in tri)
                leaves.tris.extend([face,face[::-1]])


def crown(mesh, low, wood, rng):
    p,uv,_,tri = mesh
    leaves = Mesh(wood.tier)
    leaf_rng = np.random.default_rng(621)
    seen = set()
    # Extract the start and tip from each original branch texture. Both
    # windings and triangles of a card share this diagonal.
    for ids in tri:
        start = ids[(uv[ids,0]<.1)&(uv[ids,1]>.9)]
        end = ids[(uv[ids,0]>.9)&(uv[ids,1]<.1)]
        if not len(start) or not len(end):
            continue
        root,tip = p[start[0]],p[end[0]]
        key = tuple(np.round(np.r_[root,tip],4))
        if key in seen:
            continue
        seen.add(key)
        length = np.linalg.norm(tip-root)
        axis = unit(tip-root)
        side = unit(np.cross(axis,UP))
        along = np.cross(side,axis)
        radial = unit((tip-root)*[1,0,1])
        t = np.linspace(0,1,9)[:,None]
        spine = root+(tip-root)*t*.81 + length*np.sin(t*np.pi)*(.043*radial+.022*side)
        radius = min(.019 if low else .080, length*.008)
        stride = (1,2,4)[wood.tier]
        limb(wood,spine[::stride],radius*(1-.95*t[::stride,0]),(8,5,3)[wood.tier])
        for j in range(1,9):
            phi = j*2.4+rng.uniform(-.5,.5)
            lateral = np.cos(phi)*side+np.sin(phi)*along
            origin = spine[j-1]*.32+spine[j]*.68
            extent = length*rng.uniform(.24,.35)*(1-.36*j/8)
            direction = unit(axis*(.42+.095*j)+lateral*(1.13-.08*j)+.32*UP)
            target = origin+extent*direction
            mid = origin+extent*(direction*.38+.072*axis)
            if wood.tier == 0:
                limb(wood,np.array([origin,mid,target]),radius*np.array([.34,.19,.026]),5)
            elif wood.tier == 1:
                limb(wood,np.array([origin,target]),radius*np.array([.34,.026]),3)
            spray(leaves,mid,target+.14*extent*direction+.08*extent*UP,side,rng.uniform(-1.5,1.5))
            if j%2 or low:
                spread = .36 if low else .30
                base = spine[j-1]
                end = base+length*spread*(.73*axis+.41*lateral+.22*UP)
                spray(leaves,base,end,side,phi-.44)
            spray(leaves,origin+.17*(mid-origin),mid+.31*extent*(axis-lateral*.6),along,phi)
            if wood.tier == 0:
                shoot(wood,leaves,target,direction,lateral,low,leaf_rng)
                if low or origin[1]<10:
                    shoot(wood,leaves,mid,direction,-lateral,low,leaf_rng)
            if j<8:
                spray(leaves,mid,mid+extent*(.44*axis+.34*lateral+.24*side),side,phi+.8)
        # Young shoots around the base of this bough soften the bare join.
        if low:
            for j in range(4):
                angle = j*1.63
                spray(leaves,spine[j],spine[j]+length*(.26*axis+.15*UP+.21*(side*np.cos(angle)+along*np.sin(angle))),along,angle)
    print('Basal' if low else 'Upper',len(seen),'branch axes')
    return leaves.arrays()

def join(a,b):
    return tuple(np.vstack((x,y if i<3 else y+len(a[0]))) for i,(x,y) in enumerate(zip(a,b)))


def encode(mesh):
    p,uv,n,t = mesh
    if not (len(p)<65536 and t.min()>=0 and t.max()<len(p) and np.isfinite(np.c_[p,uv,n]).all()):
        raise ValueError('Invalid tree mesh')
    a,b,c = p.astype('<f4')[t].transpose(1,0,2)
    if np.any(np.linalg.norm(np.cross(b-a,c-a),axis=1) < 1e-9):
        raise ValueError('Degenerate triangle in generated geometry')
    v = np.zeros((len(p),32),np.uint8)
    v[:,:12] = p.astype('<f4').view('u1')
    v[:,12:15] = np.rint((unit(n)[:,::-1]+1)*127.5).clip(0,255)
    v[:,15] = 255
    v[:,16:20] = [128,128,255,0]
    v[:,20:24] = [128,255,128,0]
    v[:,24:] = np.rint(np.c_[uv*2048,np.linalg.norm(p,axis=1)*67, np.zeros(len(p))]).astype('<i2').view('u1')
    return v.tobytes(), t.astype('<u2').tobytes()


def build(src, bark, dest):
    blobs = [(src/name).read_bytes() for name in ('level','level.geom')]
    if tuple(sha256(b).hexdigest() for b in blobs)!=HASHES:
        raise ValueError('Expected the unmodified Cordon archive pair')
    level,geom = [dict(chunks(b)) for b in blobs]
    visuals = dict(chunks(level[3]))
    original = visuals.copy()
    meshes, stock = {}, {}
    for i in (11636,11637,11639,11640):
        c = dict(chunks(visuals[i]))
        vb,x,n,ib,z,m = st.unpack('<6I',c[21])
        if vb or ib:
            raise ValueError('Unexpected source buffers')
        v = np.frombuffer(geom[9],np.uint8,n*32,56+x*32).reshape(n,32)
        p = v[:,:12].copy().view('<f4').astype(float)
        uv = v[:,24:28].copy().view('<i2')/2048.
        normals = unit(v[:,12:15][:,::-1]/127.5-1.)
        indices = np.frombuffer(geom[10],'<u2',m,8+2*z).astype(int)
        if i in (11636,11637):
            # Highest-detail slide windows 27 and 28 in the hash-pinned source.
            off,num = [(5025,400),(11169,742)][i-11636]
            indices = indices[off:off+num*3]
        meshes[i] = p,uv,normals,indices.reshape(-1,3)
        stock[i] = v.tobytes(),indices.astype("<u2").tobytes()
    if sha256(bark.read_bytes()).hexdigest() != '8cb7db16fe7daaa87216efc5c3868d7c5f24c9e1fa28b1ee4ab2f800c4b3cbc9':
        raise ValueError('Expected original trees_bark_a_02.dds')
    image = Image.open(bark).convert('L')
    height = np.asarray(image.filter(ImageFilter.GaussianBlur(1.4)),float)
    height = np.clip((height-height.mean())/(2*height.std()),-1.,1.)
    tiers = []
    for tier, limits in enumerate(((10.,5.4), (7.,), ())):
        # Reuse branch directions across tiers. Only tessellation, thin wood
        # and tiny leaves change, so the silhouette stays stable.
        layer = meshes.copy()
        if tier < 2:
            layer[11637] = refine(meshes[11637],1,height,.027,limits)
        wood = Mesh(tier)
        rng = np.random.default_rng(11636)
        for i in (11639,11640):
            layer[i] = crown(meshes[i], i==11639, wood, rng)
        branches = refine(meshes[11636],1,height,.010) if tier == 0 else meshes[11636]
        layer[11636] = join(branches,wood.arrays())
        tiers.append(layer)

    # HDT1 is a tagged inline OGF_SWIDATA. Window zero stays stock for
    # unmodified renderers, shadow/RT geometry and the disabled setting.
    vb,ib = [st.unpack_from('<I',geom[k])[0] for k in (9,10)]
    vertices,indices = [],[]
    for j,i in enumerate(meshes):
        windows = bytearray(st.pack('<4s4I',b'HDT1',0,0,0,4))
        v,t = stock[i]
        windows += st.pack('<IHH',0,len(t)//6,len(v)//32)
        counts = [len(t)//6]
        for layer in tiers:
            if layer[i] is meshes[i]:
                windows += windows[20:28]
                counts.append(counts[0])
                continue
            extra,faces = encode(layer[i])
            start = len(v)//32
            v += extra
            if len(v)//32 > 65535 or len(faces)//6 > 65535:
                raise ValueError('HDT1 exceeds 16-bit geometry limits')
            windows += st.pack('<IHH',len(t)//2,len(faces)//6,len(v)//32)
            t += (np.frombuffer(faces,'<u2')+start).astype('<u2').tobytes()
            counts.append(len(faces)//6)
        if not (counts[1] >= counts[2] >= counts[3] >= counts[0]):
            raise ValueError(f'Non-monotonic triangle counts for {i}: {counts}')
        for offset, count, num in st.iter_unpack('<IHH', windows[20:]):
            if offset + count*3 > len(t)//2 or num > len(v)//32 or not count:
                raise ValueError(f'Invalid HDT1 window for {i}')
            if np.frombuffer(t,'<u2',count*3,offset*2).max() >= num:
                raise ValueError(f'Index outside HDT1 vertex range for {i}')
        vertices.append(geom[9][4:52]+st.pack('<I',len(v)//32)+v)
        indices.append(st.pack('<I',len(t)//2)+t)
        c = dict(chunks(visuals[i]))
        c[21] = st.pack('<6I',vb+j,0,len(v)//32,ib+j,0,len(t)//2)
        c.pop(20,None)
        c[6] = bytes(windows)
        p = np.frombuffer(v,np.uint8).reshape(-1,32)[:,:12].copy().view('<f4')
        matrix = np.frombuffer(c[12],'<f4',16).reshape(4,4)
        wp = p@matrix[:3,:3]+matrix[3,:3]
        lo,hi = wp.min(0),wp.max(0)
        mid = (lo+hi)/2
        radius = np.linalg.norm(wp-mid,axis=1).max()+.15
        c[1] = bytes([4,11])+c[1][2:4]+st.pack('<10f',*lo,*hi,*mid,radius)
        visuals[i] = pack(c)
        print(i,len(p),'vertices, stock / near / mid / far triangles',counts, matrix[3,:3])
    for k,count,extra in [(9,vb,vertices),(10,ib,indices)]:
        geom[k] = st.pack('<I',count+len(extra))+geom[k][4:]+b''.join(extra)
    level[3] = pack(visuals)
    if {i for i in original if visuals[i]!=original[i]}!=set(meshes):
        raise ValueError('Unexpected replacement scope')
    dest.mkdir(parents=True,exist_ok=False)
    for name,data in [('level.geom',geom),('level',level)]:
        (dest/name).write_bytes(pack(data))


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ('src','bark','dest'):
        cli.add_argument(name,type=Path)
    build(**vars(cli.parse_args()))
