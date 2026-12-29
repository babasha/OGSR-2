"""Import the fixed Poly Haven glTF 2k releases. Input buffers are data only."""
import json,struct,hashlib,math
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

def verify(folder):
    # Only verified glTF buffers and base-colour images are consumed.
    assets=json.loads(Path(__file__).with_name('polyhaven.json').read_text())
    for name,entry in assets.items():
        for path,expected in entry['sha256'].items():
            f=folder/'models'/name/path
            if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest()!=expected:
                raise ValueError(f'missing or changed Poly Haven source: {name}/{path}')

def read(folder,name,index):
    root=folder/'models'/name
    info=json.loads((root/(name+'.gltf')).read_text())
    raw=(root/(name+'.bin')).read_bytes()
    def array(i):
        a=info['accessors'][i]
        b=info['bufferViews'][a['bufferView']]
        n={'SCALAR':1,'VEC3':3,'VEC2':2}[a['type']]
        dtype=np.dtype({5126:'<f4',5123:'<u2',5125:'<u4'}[a['componentType']])
        stride=b.get('byteStride',n*dtype.itemsize)
        return np.ndarray((a['count'],n),dtype,raw,b.get('byteOffset',0)+a.get('byteOffset',0),(stride,dtype.itemsize)).copy()
    part=info['meshes'][index]['primitives'][0]
    pos,uv,normal=[array(part['attributes'][k]) for k in ('POSITION','TEXCOORD_0','NORMAL')]
    idx=array(part['indices']).reshape(-1,3)
    pos[:,2]*=-1;normal[:,2]*=-1
    pos[:,[0,2]]-=(pos.max(0)+pos.min(0))[[0,2]]*.5
    pos[:,1]-=pos[:,1].min()
    return pos,uv,normal,idx[:,::-1].astype('u4').copy()

def texture(folder,name):
    path=next((folder/'models'/name/'textures').glob('*diff*.jpg'))
    return np.array(Image.open(path).convert('RGB'))

def record(texture,group,vertices,faces,rigid=False,lod_delta=0,canopy=False):
    if len(vertices)>65535 or faces.max()>=len(vertices):raise ValueError('oversized detail')
    if not 0<=group<128:raise ValueError("detail family must fit in seven bits")
    flags=0x48440000|(int(canopy)<<15)|(group<<8)|int(rigid)|(lod_delta<<1)
    return (b'details\\blend\0'+texture.encode()+b'\0'+struct.pack('<IffII',flags,1.38,1.55,len(vertices),faces.size)
           +np.asarray(vertices,'<f4').tobytes()+np.asarray(faces,'<u2').tobytes())

def stamp_leaves(grid,samples,owner,alpha):
    if alpha is not None:
        # Top half of the atlas, before packing UVs. Cutouts must not
        # become solid occluders, including at the original corners.
        size=np.array(alpha.shape[::-1])
        x,y=np.minimum((samples[:,3:].clip(0,1)*size).astype(int),size-1).T
        keep=alpha[y,x]>=128
        samples,owner=samples[keep],owner[keep]
    grid[tuple(samples[:,:3].astype(int).T)]=owner

def fill_leaves(grid,points,faces,owner=None,alpha=None):
    # Adaptive midpoint subdivision covers the leaf between widely spaced
    # rings. One subdivision step per octave, in units of a voxel.
    tri=points[faces]
    if owner is None:owner=np.ones(len(faces),dtype=grid.dtype)
    while len(tri):
        keep=np.ptp(tri[:,:,:3],axis=1).max(1)>.9
        if not keep.any():break
        a,b,c=tri[keep].transpose(1,0,2)
        owner=owner[keep]
        ab,bc,ca=(a+b)*.5,(b+c)*.5,(c+a)*.5
        for mid in (ab,bc,ca):stamp_leaves(grid,mid,owner,alpha)
        tri=np.concatenate([np.stack(x,axis=1) for x in
                            [(a,ab,ca),(b,bc,ab),(c,ca,bc),(ab,bc,ca)]])
        owner=np.tile(owner,4)

def contact_cones(pos,faces,sky=False,uv=None,alpha=None):
    """Short-range visibility for +X, -X, +Z, -Z, zenith in tuft space."""
    # Connected leaves cannot occlude their own vertices. This also avoids
    # dark seams on the central ridge and across broad, nearly flat leaves.
    roots=np.arange(len(pos),dtype=np.int32)
    while True:
        labels=roots[faces]
        lo=labels.min(axis=1)
        if np.all(labels==lo[:,None]):break
        for ids in faces.T:np.minimum.at(roots,ids,lo)
        roots=roots[roots]
    roots+=1
    pitch=.005
    p=(pos-pos.min(0))/pitch
    cell=p.astype(int)
    grid=np.zeros(cell.max(0)+1,np.int32)
    samples=p if alpha is None else np.c_[p,uv]
    stamp_leaves(grid,samples,roots,alpha)
    fill_leaves(grid,samples,faces,roots[faces[:,0]],alpha)
    # One ray per sector of a cone. Only fill the receiver bias interval,
    # leaving more distant blockers to the live shadow map.
    margin=49 if sky else 16
    volume=np.pad(grid,margin)
    stride=np.array(volume.strides)//volume.itemsize
    at=(cell+margin)@stride
    ids=volume.ravel()
    visible=np.zeros((len(p),5),np.float32)
    for k in range(6):
        yaw=(k-2.5)*math.pi/12
        y=(.14,.51,.29,.56,.18,.38)[k]
        dx,dz=math.sqrt(1-y*y)*np.array([math.cos(yaw),math.sin(yaw)])
        a=math.tau*k/6
        dirs=[[dx,y,dz],[-dx,y,-dz],[-dz,y,dx],[dz,y,-dx],
              [.49*math.cos(a),.87,.49*math.sin(a)]]
        for i,direction in enumerate(dirs):
            delta=np.rint(np.arange(2,16)[:,None]*direction).astype(int)@stride
            sample=ids[at[:,None]+delta]
            visible[:,i]+=~((sample!=0)&(sample!=roots[:,None])).any(1)
    if not sky:return visible/6.
    # Cosine-weighted visibility of the upper hemisphere. Never use the
    # tallest seed head as a surrogate for the amount of light on a leaf.
    access=np.zeros(len(p),np.float32)
    for i in range(24):
        y=math.sqrt((i+.5)/24.)
        r=math.sqrt(1.-y*y)
        d=np.array([r*math.cos(i*2.39996),y,r*math.sin(i*2.39996)])
        delta=np.rint(np.arange(2,49)[:,None]*d).astype(int)@stride
        sample=ids[at[:,None]+delta]
        access+=~((sample!=0)&(sample!=roots[:,None])).any(1)
    return visible/6.,access/24.

def pack_contact(legacy,visibility):
    # Keep the original two 23-bit mantissas exactly. Exponents 151..182
    # indicate the pilot extension, 150 in both coordinates is the old data.
    bins=np.rint(visibility.clip(0,1)*3).astype(np.uint32)
    bits=bins@np.array([1,4,16,64,256],np.uint32)
    exps=1+np.stack((bits&31,bits>>5),1).astype(int)
    return np.ldexp(legacy.astype(np.float32),exps)

def leaf_attributes(pos,uv,n,broad,faces=None,access=None):
    if access is None:
        # Top hemisphere samples in a 12 mm voxel grid. Rasterised vertex
        # occupancy is shared across stems in the same model.
        spacing=.012
        cell=np.floor((pos-pos.min(0))/spacing).astype(int)
        grid=np.zeros(cell.max(0)+1,dtype=np.uint8)
        grid[tuple(cell.T)]=1
        if faces is not None:fill_leaves(grid,(pos-pos.min(0))/spacing,faces)
        cover=np.zeros(len(pos))
        for k in range(16):
            a=k*2.39996
            y=(k+.5)/16
            r=np.sqrt(1-y*y)
            d=np.array([r*np.cos(a),y,r*np.sin(a)])
            hit=np.zeros(len(pos),bool)
            for step in range(2,16):
                q=cell+np.rint(d*step).astype(int)
                valid=((q>=0)&(q<grid.shape)).all(1)
                hit[valid]|=grid[tuple(q[valid].T)]!=0
            cover+=hit/16.
        height=(pos[:,1]-pos[:,1].min())/max(.01,np.ptp(pos[:,1]))
        access=(1.-cover)*(.07+.93*height**1.1)
    n=n/np.maximum(abs(n).sum(1,keepdims=True),1e-10)
    xy=np.where(n[:,2:]<0,(1-abs(n[:,1::-1]))*np.where(n[:,:2]>=0,1,-1),n[:,:2])
    oct7=np.rint((xy+1)*63.5).astype(int)
    a=np.rint(31*access).astype(int)+32*int(broad)
    hi=oct7+128*np.stack([a%8,a//8],1)
    return -(8388608+8192*hi+np.minimum(8191,(uv.clip(0,1)*8192).astype(int)))

def brush(rng):
    """A leafless cluster of forked woody stems with progressively finer twigs."""
    vertices=[];faces=[]
    def limb(p,d,r,depth):
        axis=d/np.linalg.norm(d)
        v=np.cross(axis,[1.,0.,0.])
        v/=np.linalg.norm(v)
        side=np.cross(axis,v)
        phase=rng.random()*6.28
        rings=[]
        for j in range(5):
            t=j*.25
            centre=p+d*t+v*math.sin(t*5)*.025*(depth+1)/3+side*rng.uniform(-.006,.006)*t
            rings.append(centre)
            b=len(vertices)
            for k in range(4):
                a=phase+k*math.pi/2
                normal=v*math.cos(a)+side*math.sin(a)
                vertices.append([*(centre+normal*r*(1.-.89*t)),.05+k*.01,.08+.8*t,*normal])
                if j:
                    m=b+k; nn=b+(k+1)%4
                    faces.extend([[m-4,m,nn],[m-4,nn,nn-4]])
        if depth:
            for j in (1,2,3):
                ang=phase+2.4*j
                lateral=v*math.cos(ang)+side*math.sin(ang)
                limb(rings[j],d*rng.uniform(.19,.42)+lateral*np.linalg.norm(d)*.21,r*.46,depth-1)
    for i in range(9):
        a=i*2.4
        limb(np.array([0.,-.03,0.]),np.array([.23*math.cos(a),rng.uniform(.25,.62),.23*math.sin(a)]),rng.uniform(.003,.006),2)
    v=np.array(vertices)
    return v[:,:3],v[:,3:5],v[:,5:],np.array(faces)

def vertex_normals(p,faces):
    a,b,c=p[faces].transpose(1,0,2)
    fn=np.cross(b-a,c-a)
    fn/=np.maximum(np.linalg.norm(fn,axis=1,keepdims=True),1e-12)
    acc=np.zeros_like(p,dtype=float)
    for indices in faces.T:np.add.at(acc,indices,fn)
    return acc/np.maximum(np.linalg.norm(acc,axis=1,keepdims=True),1e-12)

def canopy(rng,height,variant):
    # A basal stem and opposite pairs of folded serrated leaves. The blades
    # sample the intact central nettle leaf rather than the transparent margin.
    v=[];faces=[]
    for stem in range([2,3,2][variant]):
        h=height*(1 if stem==0 else rng.uniform(.45,.84))
        yaw=stem*2.399+variant*.83
        tiers=6 if not stem else 4
        lean=np.array([np.cos(yaw),0,np.sin(yaw)])*rng.uniform(.055,.135)
        def axis(t):return lean*(.2+t**1.45)+[0.,h*t-.016,0.]
        for j in range(tiers+1):
            p=axis(j/tiers);b=len(v)
            for i in range(5):
                a=i*math.tau/5
                v.append([*(p+np.array([np.cos(a),0,np.sin(a)])*(.0035-.002*j/tiers)),.48,.82])
                if j:
                    m=b+i;l=b+(i+1)%5
                    faces.extend([[m-5,l-5,m],[m,l-5,l]])
        for j in range(tiers):
            f=(j+1)/tiers
            for k in range(2):
                a=yaw+j*1.56+math.pi*k+rng.uniform(-.19,.19)
                u=np.array([np.cos(a),0,np.sin(a)])
                w=np.cross([0,1,0],u)
                start=axis(f)
                size=rng.uniform(.135,.188)*(1.-.48*f**3)*(.82 if stem else 1.)
                # Older pairs hang below the petiole. At the crown the
                # leaves reach upwards and have narrower, less curled margins.
                slope=rng.uniform(.07,.34)+.45*f
                fall=rng.uniform(.38,.72)+.26*(1.-f)
                twist=rng.uniform(-.63,.63)
                # Bare petiole leading into a folded blade. Keep veins parallel
                # to the midrib for all three source leaves in the nettle atlas.
                origin,tip,span=[
                    ((245,418),(244,340),109),
                    ((106,191),(35,199),94),
                    ((85,77),(26,77),102)
                ][(variant+j+k+stem)%3]
                mid=np.subtract(tip,origin)
                across=np.array([-mid[1],mid[0]])*(span/np.linalg.norm(mid))
                petiole=size*(.21+.06*math.cos(a*5))
                for ring in range(3):
                    t=ring*.5
                    base=len(v)
                    for i in range(4):
                        phi=i*math.pi/2
                        p=start+petiole*(u*t+[0,.62*t-.18*t*t,0])
                        q=p+.0014*(math.cos(phi)*w+[0,math.sin(phi),0])
                        v.append([*q,.48,.82])
                        if ring:
                            m=base+i;l=base+(i+1)%4
                            faces.extend([[m-4,m,l],[m-4,l,l-4]])
                start=start+petiole*(u+[0,.44,0])
                size-=petiole*.58
                for row in range(17):
                    x=row/16
                    # Sun-facing ridge tilts independently of the leaf tip.
                    p=start+size*(u*x+[0,slope*x-fall*x*x,0])
                    profile=(.32-.07*f)*max(.025,math.sin(x*math.pi)**.76)*(1.38-.83*x)
                    b=len(v)
                    for column in range(5):
                        y=(column-2)*.5
                        d=profile*y*(1.-(.09+.045*math.sin(a+row)) if column in (0,4) and row%2 else 1.)
                        q=p+size*(w*d+[0,twist*x*d-(.18+.28*x)*abs(d)+.011*math.sin(21*x+a)*abs(y),0])
                        # Midrib from base to tip, all inside the scan.
                        v.append([*q,*((origin+mid*x+across*d)/512.)])
                        if row and column:
                            m=b+column;faces.extend([[m-6,m-1,m],[m-6,m,m-5]])
    v=np.array(v);faces=np.array(faces)
    return v[:,:3],v[:,3:5],vertex_normals(v[:,:3],faces),faces

def tuft(rng,height,variant=0,far=False,dry_grass=False):
    # Folded, twisted blades. The central ridge is real geometry, so the
    # two sides reflect different directions even in a normal-free mip.
    v=[];tri=[]
    lean=rng.uniform(-.07,.07,3);lean[1]=0
    blades=38 if far else [274,206,316][variant]
    # Several off-centre fans share a crown. Their axes and age correlate
    # locally, while adjacent fans lean and senesce independently.
    fans=[]
    for j in range([5,4,6][variant]):
        phi=j*2.39996+rng.uniform(-.44,.44)
        axis=np.array([math.cos(phi),0.,math.sin(phi)])
        fans.append((axis*rng.uniform(.009,.085),axis*rng.uniform(.035,.14),
                     rng.uniform(.78,1.15),rng.uniform(.04,.37)))
    smooth=[]
    # Separate random stream for mature outer sheaths and broken tips.
    shape=np.random.default_rng([143,variant,int(dry_grass)])
    # Older outer blades form a second, low skirt around each fan.
    # Keep a separate sequence so the standing blades stay put.
    skirt=np.random.default_rng([814,variant])
    for i in range(blades):
        root,drape,vigour,age=fans[i%len(fans)]
        theta=i*2.39996+rng.normal(0,.25)
        radial=np.array([np.cos(theta),0,np.sin(theta)])
        side=np.cross(radial,[0,1,0])
        r=np.sqrt(rng.random())
        width=rng.uniform(.00135,.00315)*(2.5 if far else 1.)
        length=height*vigour*rng.uniform(.65,1.02)*(1.-.43*r**2)
        # Bend along the blade, preserving arc length as the outer leaves
        # age. An outer blade can hang below the shoulder of the crown.
        initial=.04+r*r*.44
        sweep=rng.uniform(.4,1.15)+r**1.7*1.84
        dry=dry_grass or i%([14,13,17] if far else [37,21,43])[variant]==0
        if dry:
            length*=rng.uniform(.98,1.32) if far else rng.uniform(.91,1.25)
            width*=.54 if far else .56
            sweep*=.66
        u=rng.uniform(.83,.94) if dry else min(.76,age+rng.uniform(.0,.19))
        if not dry and not far and height>.3:
            weathered=skirt.random()<(.09+.37*r*r)
            if weathered:
                # Partial senescence: some pale veins, mostly russet tips.
                u=skirt.uniform(.58,.77)
                length*=skirt.uniform(1.08,1.32)
                initial+=.07
                sweep+=skirt.uniform(.15,.63)
                width*=.78
            elif r<.61:
                # A tighter crown with space between adjacent fans.
                length*=skirt.uniform(.93,1.19)
                sweep*=.83
        tilt=drape+lean*rng.uniform(.45,1.35)+side*rng.uniform(-.11,.11)
        tilt*=min(.46,.26*length/np.linalg.norm(tilt))
        arc=radial+.79*drape/np.linalg.norm(drape)
        arc/=np.linalg.norm(arc)
        shoulder=shape.uniform(.47,.83)
        # The returning tip of an old blade must stay above its root.
        sweep=min(sweep,math.pi-2*initial-.08)
        phase=rng.uniform(-1,1);twist=rng.uniform(-1.65,1.65)
        ridge=rng.uniform(.14,.35)
        # Outer blades buckle under their own weight, some have a bent tip.
        hinge=shoulder
        kink=min(.052,length*.13)*math.sin(3.*theta+phase)
        lateral=side.copy()
        if far:
            kink=0.
            twist*=.5
            sweep*=.89
        for j in range(4 if far else 8):
            b=len(v)
            t=j/(3 if far else 7)
            angle=initial+sweep*t
            rise=length*(math.sin(angle)-math.sin(initial))/sweep
            reach=length*(math.cos(initial)-math.cos(angle))/sweep
            p=root+tilt*t*t+radial*.029*r+arc*reach+[0,rise-.014,0]
            tangent=2*t*tilt+length*(arc*math.sin(angle)+[0,math.cos(angle),0])
            if t>hinge:
                p+=side*kink*(t-hinge)
                tangent+=side*kink
            tangent/=np.linalg.norm(tangent)
            # Transport the section through the bend without flipping when
            # a drooping tip crosses the horizontal.
            normal=np.cross(lateral,tangent);normal/=np.linalg.norm(normal)
            lateral=np.cross(tangent,normal)
            angle=phase+t*twist
            across=np.cross(tangent,normal)*np.cos(angle)+normal*np.sin(angle)
            fold=np.cross(across,tangent)
            for col in range(3):
                d=col-1
                smooth.append((fold-.89*d*across)/np.sqrt(1.+.89**2*d*d))
                q=p+width*(1.-.96*t**2.3)*(d*across+ridge*abs(d)*fold)
                v.append([*q,u+d*.002+.001*t,.94-.88*t])
                if j and col:
                    m=b+col;tri.extend([[m-4,m-3,m],[m-4,m,m-1]])
    # Fold actual leaves over a midrib. Keep them below the dry outer blades.
    for vertex in v:vertex[3]*=.48
    # Persistent spent culms with fine side shoots. Rooted in the same fan,
    # but free of the regular radial envelope of the soft blades.
    if not far and height>.3:
        stems=np.random.default_rng(variant+871)
        def culm(path,radius):
            side=np.array([1.,0.,0.])
            for i,p in enumerate(path):
                axis=path[min(i+1,len(path)-1)]-path[max(0,i-1)]
                axis/=np.linalg.norm(axis)
                t=np.cross(axis,side);t/=np.linalg.norm(t)
                side=np.cross(t,axis)
                base=len(v)
                q=i/(len(path)-1)
                for k in range(4):
                    radial=(side,t,-side,-t)[k]
                    v.append([*(p+radial*radius*(1-.74*q)),.439+.002*k,.49-.43*q])
                    if i:
                        b=base+k;c=base+(k+1)%4
                        tri.extend([[b-4,c-4,c],[b-4,c,b]])
        for i in range([2,4,3][variant]):
            delta=np.array([stems.uniform(-.28,.28),height*stems.uniform(.63,1.10),stems.uniform(-.28,.28)])
            pts=[fans[i%len(fans)][0]+[0.,-.017,0.]]
            for k in range(6):
                pts.append(pts[-1]+delta/6+stems.uniform(-.038,.038,3))
            culm(pts,.00128)
            # Spent panicles. Uneven opposing branchlets and short awns,
            # with a few bare stalks mixed in.
            if i==0 or (variant==1 and i==2):
                pan=np.random.default_rng([913,variant,i])
                for whorl in range(6):
                    t=whorl/6.
                    node=pts[-2]*(1.-t)+pts[-1]*t
                    phi=whorl*2.4+i
                    ray=np.array([math.cos(phi),pan.uniform(.3,1.7),math.sin(phi)])
                    tip=node+ray*(.044-.03*t)
                    culm([node,tip],.00064)
                    for sign in (-1,1):
                        awn=ray*.007+[sign*.006,.01,sign*.003]
                        culm([tip,tip+awn],.00105)
            for k in (2,4,5):
                d=delta*.1+stems.uniform(-.058,.058,3)
                culm([pts[k],pts[k]+d,pts[k]+1.55*d+np.linalg.norm(d)*stems.uniform(-.15,.15,3)],.00078)
    for leaf in range(0 if far else 65):
        a=rng.uniform(0,2*math.pi)
        u=np.array([math.cos(a),0,math.sin(a)])
        z=np.cross([0,1,0],u)
        centre=np.array([*rng.uniform(-.2,.2,2),rng.uniform(.004,.022)])[[0,2,1]]
        r=rng.uniform(.041,.081)
        ix,iy=rng.integers(4,size=2)
        for j in range(3):
            b=len(v)
            for k in range(3):
                q=centre+r*((j-1)*u+(k-1)*z)+[0,.006*(j-1)**2+.005*(k-1)**2,0]
                v.append([*q,.5+.125*(ix+.01+j*.49),.5*(iy+.01+k*.49)/4])
                if j*k:tri.extend([[b+k-4,b+k-3,b+k],[b+k-4,b+k,b+k-1]])
    v=np.array(v)
    n=vertex_normals(v[:,:3],np.array(tri))
    n[:len(smooth)]=smooth
    return v[:,:3],v[:,3:5],n,np.array(tri)

def dry_leaf_roughness(scan,rust):
    # GGX alpha = perceptual roughness squared. Combine the scanned lobe
    # with a broad dry cuticle lobe before the runtime rain film is applied.
    cuticle=.48+.22*rust
    return np.minimum(.85,np.hypot(scan*scan,cuticle*cuticle)**.5)

def vegetation(folder,level,dds,tex,contact=False):
    verify(folder)
    result=[];far_models=[]
    for family,(name,choices,heights,tint) in enumerate([
        ('grass_bermuda_01',[0,1,2],[.17,.24,.22],[.31,.34,.25]),
        ('grass_medium_02',[0,1,2],[.55,.63,.56],[.32,.34,.25]),
        ('nettle_plant',[0,1,3],[.67,.63,.56],[.54,.68,.66]),
        ('weed_plant_02',[1,2,3],[.23,.21,.29],[.58,.54,.39]),
        ('grass_medium_02',[2,0,1],[.68,.78,.62],[.36,.33,.31]),
        ('dry_branches_medium_01',[0,1,2],[.09,.12,.24],[.81,.76,.72])]):
        # Keep ageing patterns stable when a different species changes topology.
        rng=np.random.default_rng([498,family])
        color=texture(folder,name)
        alpha=np.full(color.shape[:2],255,np.uint8)
        if family!=5:
            alpha=tex(name,'alpha')
            if alpha.dtype==np.uint16:alpha=np.uint8(alpha/257)
            alpha=cv2.resize(alpha,(2048,2048),interpolation=cv2.INTER_AREA)
        if family==4:color=cv2.resize(tex(name,'dry_diff'),(2048,2048),interpolation=cv2.INTER_AREA)
        gray=color.mean(2,keepdims=True)
        rgb=(color*.52+gray*.48)*np.array(tint)
        if family in (2,3):
            old=cv2.resize(rng.random((9,9)),(2048,2048),interpolation=cv2.INTER_CUBIC)
            # Irregular rust on old lamina, some green remains near the veins.
            rust=np.clip((old-.71)*2.1,0.,1.)[:,:,None]
            rgb*=np.array([.76,.74,.79])*(1.-rust)+np.array([.93,.54,.43])*rust
            for _ in range(90):
                cv2.ellipse(alpha,tuple(rng.integers(2048,size=2)),(6,13),float(rng.integers(180)),0,360,0,-1)
        # Extend edge colour into empty texels. Multiplying by alpha before
        # mip generation used to leave a dark ragged band on long leaf cards.
        rgb=np.uint8(rgb.clip(0,255))
        rgb[alpha<50]=cv2.dilate(rgb,np.ones((9,9),'u1'))[alpha<50]
        if family==5:
            rgb=np.uint8(np.clip(rgb*.51+rgb.mean(2,keepdims=True)*.49,0,255))
        if family==4:
            rgb=np.uint8(rgb*.5+gray*.46)
        key=f'tuft_species_{family}'
        normals=np.array(Image.open(next((folder/'models'/name/'textures').glob('*nor_gl*.jpg'))).convert('RGB'))
        if family in (0,1,4):
            # Material varies from deep green at the crown to dry tips.
            grad=np.linspace(1,0,2048)[:,None,None]
            age=cv2.resize(rng.random((1,88)),(2048,1))[...,None]
            # Longitudinal pigments: muted green, oxidised tips and grey straw.
            u=np.linspace(0.,1.,2048,dtype='f')[None,:,None]
            age=.81*u+.19*age
            senescence=np.clip((age+.31*grad-.60)*4,0.,1.)
            straw=np.clip((u-.79)*55,0.,1.)
            base_green=(1.-age)*[9,24,16]+age*[25,38,21]
            colour=(1.-senescence)*base_green+senescence*[51,43,37]
            # The outer sheath turns into dry fibre first. A broken
            # culm is pale near its tip but stained near the ground.
            fibre=straw*np.clip((grad-.09)*2.,0.,1.)
            # Partially dried blades retain the darker green lower sheath.
            # Bleaching follows the fibres, not a horizontal band across a clump.
            fade=np.clip((u-.54)*5.,0.,1.)*np.clip((.39+grad*.78+age*.33-.66)*2.,0.,1.)*(1.-straw)
            colour=colour*(1.-fade)+fade*[105,91,73]
            colour=colour*(1.-fibre)+fibre*[168,158,147]
            rgb=np.uint8((.09+.91*grad**1.39)*colour)
            alpha.fill(255)
            normals=np.full_like(rgb,[128,128,255])
            normals[:,:,0]=np.uint8(128+21*np.sin(np.arange(2048)*.64))
            base=folder/'LeafSet030/png'
            def leaf_map(ch,mode):
                image=Image.open(base/('LeafSet030_2K-PNG_'+ch+'.png')).convert(mode)
                return cv2.resize(np.asarray(image),(1024,1024),interpolation=cv2.INTER_AREA)
            rgb[:,:1024]=cv2.resize(rgb,(1024,2048),interpolation=cv2.INTER_AREA)
            alpha[:,1024:]=0
            alpha[:1024,1024:]=leaf_map('Opacity','L')
            fall=leaf_map('Color','RGB').astype('f')
            rgb[:1024,1024:]=np.uint8((.49*fall+.51*fall.mean(2,keepdims=True))*[.26,.23,.21])
            normals[:1024,1024:]=leaf_map('NormalGL','RGB')
        # The sampler may decode sRGB. Blue carries a transfer marker;
        # alpha is always linear and stores perceptual roughness.
        rough=np.full(alpha.shape,[.46,.37,.39,.43,.75,.76][family],dtype='f')
        if family in (2,3):
            source=tex(name,'rough')
            if source.ndim==3:source=source[:,:,0]
            source=cv2.resize(source.astype('f')/np.iinfo(source.dtype).max,(2048,2048))
            rough=dry_leaf_roughness(source,rust[:,:,0])
        if family in (0,1,4):
            rough[:,1024:]=.71
            rough[:,:810]+=np.float32(.18*senescence[:,:1620:2,0])
            rough[:,810:1024]=.76
        normals[:,:,2]=128
        atlas=np.vstack([np.dstack([rgb,alpha]),np.dstack([normals,np.uint8(255*rough)])])
        dds(level/(key+'.dds'),atlas)
        for age,(index,height) in enumerate(zip(choices,heights)):
            rng=np.random.default_rng([498,family,age,1])
            grass=family in (0,1,4)
            if grass:
                pos,uv,n,tri=tuft(rng,height,age,dry_grass=family==4)
            elif family==2 and age!=0:
                pos,uv,n,tri=canopy(rng,height,age)
            elif family==5 and age==2:
                pos,uv,n,tri=brush(rng)
            else:
                pos,uv,n,tri=read(folder,name,index)
                scale=height/max(.001,np.ptp(pos[:,1]))
                if family==3:scale=min(scale,1.65)
                if family==5:scale=min(scale,.68)
                pos*=scale
                pos[:,1]-=.051 if family==5 else .014
            if family==5 and age==2:
                # Twig forks grow from the same base with independent yaw.
                axes=np.linspace(0,2*np.pi,3,endpoint=False)
                root=pos[pos[:,1].argmin()].copy()
                pos-=root

                count=len(pos)
                for j,angle in enumerate(axes[1:]):
                    c,s=np.cos(angle),np.sin(angle)
                    rot=np.array([[c,0,s],[0,1,0],[-s,0,c]])
                    t0=len(pos)
                    pos=np.vstack([pos,pos[:count]@rot*(.55+.14*j)])
                    uv=np.vstack([uv,uv[:count]])
                    n=np.vstack([n,n[:count]@rot])
                    tri=np.vstack([tri,tri[:len(tri)//(j+1)]+t0])
                pos[:,1]-=.024
            solid=grass or (family==2 and age!=0)
            cones,access=(contact_cones(pos,tri,sky=True,uv=uv,alpha=alpha if family!=5 else None)
                          if contact else (None,None))
            attrs=leaf_attributes(pos,uv,n,family in (2,3),tri if solid else None,access)
            vertices=np.c_[pos,pack_contact(attrs,cones) if cones is not None else attrs]
            offset=0
            if grass:
                if age==0:
                    p,q,m,idx=tuft(np.random.default_rng(2100+family),np.mean(heights),far=True,dry_grass=family==4)
                    far_models.append(record(key,family,np.c_[p,leaf_attributes(p,q,m,False,idx)],idx))
                offset=18+len(far_models)-1-len(result)
            result.append(record(key,family,vertices,tri,family==5,offset,canopy=contact))
    return result+far_models
