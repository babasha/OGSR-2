"""Bake the rookie street. Inputs: official Poly Haven maps and active summer level.details."""
import argparse, struct, math, random, hashlib
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

cv2.setNumThreads(3)
args=argparse.ArgumentParser()
args.add_argument('materials',type=Path)
args.add_argument('details',type=Path)
args.add_argument('output',type=Path)
args.add_argument('source',type=Path)
args.add_argument('--rules',type=Path,default=Path(__file__).with_name('rookie.json'))
args.add_argument('--leaf-contact',action='store_true',help='Bake directional tuft shadows (requires matching detail shaders)')
args.add_argument('--plot',default='street')
args.add_argument('--vegetation-only',action='store_true')
args.add_argument('--patch-details',type=Path,help='Merge a vegetation-only pilot into an existing habitat field')
args.add_argument('--understory-from',type=Path,help='Read-only street atlas to blend a humus bed inside the test plot')
args.add_argument('--field-only',action='store_true')
a=args.parse_args()
import json,ecology
rules=json.loads(a.rules.read_text())
a.output.parent.mkdir(exist_ok=True,parents=True)
env,packed=ecology.field(a.source,rules,a.plot,a.output.parent)
if a.field_only:
    np.save(a.output.parent/(a.plot+'-field.npy'),packed)
    raise SystemExit(0)
if a.plot!='street' and not a.vegetation_only:args.error('use --vegetation-only for other plots')

if hashlib.sha256(a.details.read_bytes()).hexdigest() != 'db17bfb3f51c22ca8d7202afd9d0f8c8982fcfd1e30d50b0099b6878ce9fb88c':
    args.error('Expected Cordon level.details from S.G.C_Summer.sq_addons')
level=a.output/'levels/l01_escape'
level.mkdir(exist_ok=True,parents=True)

def tex(name,key):
    p=next((a.materials/name).glob(f'*_{key}_*.png'))
    return np.array(Image.open(p).convert('RGB') if key in ('diff','dry_diff','nor_gl') else Image.open(p))

def dds(p,im):
    p.parent.mkdir(parents=True,exist_ok=True)
    h,w=im.shape[:2]
    n=min(w,h).bit_length()
    with p.open('wb') as f:
        f.write(b'DDS '+struct.pack('<31I',124,0x2100f,h,w,w*4,0,n,*([0]*11),32,65,0,32,255,65280,16711680,4278190080,0x401008,0,0,0,0))
        for i in range(n):
            f.write(im.tobytes())
            if i+1<n: im=cv2.resize(im,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)

def center(x):
    return -145.54+.36*np.sin((x+191)*.31)+.20*np.sin((x+204)*.61)

def soil():
    # All lengths in metres. Keep wheel tracks continuous across the entire strip.
    ox,oz=-214,-154
    res=128
    x,z=np.meshgrid(ox+(np.arange(res*32,dtype='f')+.5)/res,oz+(np.arange(res*16,dtype='f')+.5)/res)
    rng=np.random.default_rng(91)
    def noise(f):
        return cv2.resize(rng.standard_normal((16*f,32*f),dtype='f'),x.shape[::-1],interpolation=cv2.INTER_CUBIC)
    def clip(t):return t.clip(0,1)
    def sat(t):return clip(t)**2*(3-2*clip(t))
    slow,grain,small=noise(1),noise(4),noise(16)
    d=z-center(x)
    axle=abs(d+.025*grain+.012*small)-.91-.084*np.cos(x*1.7)
    rut=np.exp(-(axle/.303)**2)
    crown=np.exp(-((abs(axle)-.38)/.175)**2)
    edge=sat((abs(d)+.18*slow+.077*grain+.03*small-1.97)/1.08)
    gravel=clip(.37+.28*slow+.18*grain+.11*small+.17*crown-.12*rut)
    tracks=clip(.17+.43*rut+.10*grain)
    total=np.zeros((*x.shape,7),'f')
    for name,period,weight in [('gravel_road',2.5,gravel),('muddy_tracks',3.7,(1-gravel)*tracks),('brown_mud_02',2.6,(1-gravel)*(1-tracks))]:
        u=(d+.06*slow+.012*grain)*2048/period
        v=(x+.04*grain+.13*slow)*2048/period
        def sample(key):
            t=tex(name,key)
            return cv2.remap(t,u,v,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f')/np.iinfo(t.dtype).max
        c=sample('diff')
        c*=dict(gravel_road=.98,brown_mud_02=1.21,muddy_tracks=1.45)[name]
        c=.52*c+.48*c.mean(2,keepdims=True)
        c+=.65*(c-cv2.GaussianBlur(c,(9,9),2.2))
        total[:,:,:3]+=c*weight[:,:,None]
        total[:,:,3]+=sample('disp')*weight
        total[:,:,4:6]+=sample('nor_gl')[:,:,:2]*weight[:,:,None]
        total[:,:,6]+=sample('rough')*weight
    import road_mesh
    macro=.054*crown-.051*rut+.015*slow+.009*grain+.019*np.exp(-(d/.35)**2)
    macro*=sat((2.05-abs(d))/.55)*sat((15-abs(x+198))/2)
    macro=cv2.GaussianBlur(macro,(31,31),6).clip(-.065,.066)
    road_mesh.build(a.source,level/'level.street.mesh',macro)
    sink=clip(.39+.46*rut-.26*crown-.12*edge+.075*slow+.058*grain+.03*small-.56*(total[:,:,3]-.5))
    water=sat((sink-.775)*6)*sat((slow+.59)*1.4)*sat((rut-.55)*3)
    sink=np.minimum(sink,.76)
    color=total[:,:,:3]*(.745-.115*rut-.13*water+.069*grain+.10*small-.036*crown)[:,:,None]
    color*=np.array([1,.905,.891],dtype="f")
    color=color*(1-edge[:,:,None]*np.array([.39,.34,.42],'f'))
    # Loose stones have actual geometry. The terrain bake owns no decals.
    bank=sat((rut+.58*crown+.13*slow-.15)*1.75)
    color*=((1.-.21*bank)[:,:,None]*np.array([.96,.995,1.065],'f'))
    water=np.maximum(water,.42*bank)
    dz,dx=np.gradient(cv2.GaussianBlur(sink,(5,5),1.15))
    shape=np.stack((dx*res*.029+.5-total[:,:,5],dz*res*.029+total[:,:,4]-.5),axis=2)
    shape*=.5/np.sqrt(1+(shape**2).sum(2,keepdims=True))
    # Zero roughness marks the untouched perimeter.
    fade=sat((4.12-abs(d)+.16*slow)/1.55)
    bottom=np.dstack((shape+.5,clip(total[:,:,6]+.12-.19*rut)*fade,water))
    atlas=np.vstack((np.dstack((color,sink)),bottom))
    out=np.uint8(clip(atlas)*255+.5)
    out[0,0]=list(struct.pack('<HH',32768+ox,32768+oz))
    # Colour + height, GL normal XY + roughness at original scan resolution.
    scans=[]
    x0,z0,w0,h0=rules['plots'][a.plot]
    sky=cv2.remap(env.sky,(x-x0)*16,(z-z0)*16,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    sky=np.uint8(cv2.resize(sky,(2048,2048))*255)
    for name in ('brown_mud_02','gravel_road'):
        height=tex(name,'disp')
        rough=tex(name,'rough')
        scans.append(np.hstack([np.dstack([tex(name,'diff'),np.uint8(height*(255./np.iinfo(height.dtype).max))]),
                                np.dstack([tex(name,'nor_gl')[:,:,:2],np.uint8(rough*(255./np.iinfo(rough.dtype).max)),sky])]))
    dds(a.output/'textures/terrain/terrain_escape_street_detail.dds',np.vstack(scans))
    dds(a.output/'textures/terrain/terrain_escape_street.dds',out)

if not a.vegetation_only:soil()

def chunk(i,b):
    return struct.pack('<II',i,len(b))+b

def plants():
    import scans,verge
    plants=scans.vegetation(a.materials,level,dds,tex,contact=a.leaf_contact)
    if not a.vegetation_only:verge.build(env,a.output,center,a.materials,dds)
    raw=a.details.read_bytes()
    chunks={}
    i=0
    while i<len(raw):
        k,l=struct.unpack_from('<II',raw,i);chunks[k]=raw[i+8:i+8+l];i+=l+8
    version,count,sx,sz,nx,nz=struct.unpack('<6I',chunks[0])
    assert (version,count,sx,sz,nx,nz)==(3,21,340,317,724,723),'expected active S.G.C_Summer Cordon details'
    slots=bytearray(chunks[2])
    x0,z0,width,depth=rules['plots'][a.plot]
    for x in range(x0,x0+width,2):
        for z in range(z0,z0+depth,2):
            if not (0<=x//2+sx<nx and 0<=z//2+sz<nz):raise ValueError('outside level')
            off=((z//2+sz)*nx+x//2+sx)*16
            bits=struct.unpack_from('<Q',slots,off)[0]&~(0xffffff<<20)
            # Fully covered marker slots defer selection to the fine field.
            struct.pack_into('<Q4H',slots,off,bits|((count|0xffffc0)<<20),65535,0,0,0)
    packed[:,:,4:]+=count
    models=chunks[1]+b''.join(chunk(count+i,p) for i,p in enumerate(plants))
    header=struct.pack('<6I',version,count+len(plants),sx,sz,nx,nz)
    field=struct.pack('<4i',x0,z0,width,depth)+packed.tobytes()
    if a.patch_details:
        from level_geometry import chunks as read_chunks
        if not a.vegetation_only:args.error('--patch-details requires --vegetation-only')
        prior=dict(read_chunks(a.patch_details.read_bytes()))
        old=struct.unpack('<6I',prior[0])
        first=old[1]
        if first+len(plants)>64 or old[0]!=version or old[2:]!=(sx,sz,nx,nz):
            raise ValueError('incompatible detail source or too many species')
        x,z,w,h=struct.unpack_from('<4i',prior[0x5848])
        i,j=(x0-x)*8,(z0-z)*8
        if min(i,j)<0 or i+width*8>w*8 or j+depth*8>h*8:
            raise ValueError('patch falls outside habitat')
        base=np.frombuffer(prior[0x5848][16:],'u1').reshape(h*8,w*8,8).copy()
        packed[:,:,4:]+=first-count
        base[j:j+depth*8,i:i+width*8]=packed
        prior[0]=struct.pack('<6I',version,first+len(plants),sx,sz,nx,nz)
        prior[1]+=b''.join(chunk(first+i,p) for i,p in enumerate(plants))
        # Keep slot lighting, flags and full coverage. Only the tagged model
        # index changes, so coverage is not applied twice by the generator.
        heights=[]
        for plant in plants:
            body=plant.split(bytes(1),2)[2]
            _,lo,hi,n,_=struct.unpack_from('<IffII',body)
            ymax=np.frombuffer(body,'<f4',n*5,20).reshape(n,5)[:,1].max()
            heights.append(max(0.,ymax)*(.25*lo+.45*hi))
        markers=ecology.canopy_markers(packed,first,heights)
        patched=bytearray(prior[2])
        for row,col in np.ndindex(markers.shape):
            offset=((z0//2+sz+row)*nx+x0//2+sx+col)*16
            flags=struct.unpack_from('<Q',patched,offset)[0]
            if (flags>>20)&0xffffff != (count|0xffffc0):
                raise ValueError('patch must replace tagged street slots only')
            struct.pack_into('<Q',patched,offset,(flags&~(63<<20))|(int(markers[row,col])<<20))
        prior[2]=bytes(patched)
        prior[0x5848]=prior[0x5848][:16]+base.tobytes()
        (level/'level.street.details').write_bytes(b''.join(chunk(k,b) for k,b in prior.items()))
        return
    (level/'level.street.details').write_bytes(chunk(1,models)+chunk(2,slots)+chunk(0,header)+chunk(0x5848,field))

def understory(src):
    # The street atlas already spans the verge. Preserve its height and
    # hydrology and both road tracks, including their feathered shoulders.
    data=src.read_bytes()
    if data[:4]!=b'DDS ' or struct.unpack_from('<II',data,12)!=(4096,4096) or struct.unpack_from('<II',data,88)!=(32,255):
        raise ValueError('expected RGBA8 street atlas')
    atlas=np.frombuffer(data,'u1',4096*4096*4,128).reshape(4096,4096,4).copy()
    ox,oz=np.array(struct.unpack_from('<HH',data,128))-32768
    x,z,w,h=rules['plots'][a.plot]
    i,j=(x-ox)*128,(z-oz)*128
    if min(i,j)<0 or i+w*128>4096 or j+h*128>2048:
        raise ValueError('plot outside soil atlas')
    yy,xx=np.indices((h*128,w*128),dtype='f')/128+.5/128
    edge=np.minimum(np.minimum(xx,w-xx),np.minimum(yy,h-yy))
    leaf=cv2.resize(env.map.max(2).astype('f')/255,(w*128,h*128))
    dist=abs(z+yy-center(x+xx))
    mix=np.clip(edge/.25,0,1)*np.clip((dist-2.6)/.48,0,1)
    mix*=.66+.34*cv2.GaussianBlur(leaf,(0,0),11)
    def layer(key):
        tile=tex('brown_mud_02',key)
        return cv2.remap(tile,xx*870,yy*870,cv2.INTER_LINEAR,borderMode=cv2.BORDER_WRAP).astype('f')/np.iinfo(tile.dtype).max
    def blend(dst,src):
        dst[:]=np.rint(dst*(1-mix[:,:,None])+255*src*mix[:,:,None]).clip(0,255)
    blend(atlas[j:j+h*128,i:i+w*128,:3],layer('diff')*[.65,.59,.61])
    n=layer('nor_gl')
    blend(atlas[2048+j:2048+j+h*128,i:i+w*128,:3],np.dstack((1-n[:,:,1],n[:,:,0],.76+.12*leaf)))
    dds(a.output/'textures/terrain'/src.name,atlas)

plants()
if a.understory_from:
    if not a.patch_details:args.error('understory requires an isolated patch')
    understory(a.understory_from)
