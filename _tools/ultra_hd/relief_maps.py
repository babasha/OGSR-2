"""Compile local +Z Blender projections in metres. No input colour is sampled."""
import argparse
import csv
from pathlib import Path
import struct

import numpy as np
from PIL import Image

SCALE = .02


def combine(base, damage, weight):
    """Large unique damage is optional. Apply pinning after both displacements."""
    if np.any((weight < 0) | (weight > 1)):
        raise ValueError('weight outside [0,1]')
    h = (base if damage is None else base+damage)*weight
    if not np.isfinite(h).all() or np.max(abs(h)) > SCALE:
        raise ValueError('use explicit geometry above two centimetres')
    return h


def bc4(data, alpha=False):
    # BC3 alpha and BC4 have identical scalar blocks. Keep the BC3 RGB plane
    # constant to isolate height precision. Replicate partial blocks at mip tail.
    n = len(data)
    a = np.pad(data, (0, max(0,4-n)),mode='edge')
    b = a.reshape(len(a)//4,4,-1,4).transpose(0,2,1,3).reshape(-1,16)
    lo = np.rint(b.min(1)*255).astype('i')
    hi = np.rint(b.max(1)*255).astype('i')
    palette = np.stack([hi,lo]+[((7-i)*hi+i*lo)/7 for i in range(1,7)],axis=1)
    ids = abs(b[:,:,None]*255-palette[:,None,:]).argmin(2)
    packed = hi.astype('int64')+(lo<<8)+np.sum(ids << np.arange(16,64,3),axis=1)
    decoded = np.take_along_axis(palette,ids,axis=1).reshape(len(a)//4,-1,4,4)
    out = decoded.transpose(0,2,1,3).reshape(a.shape)[:n,:n]/255
    if alpha:
        packed = np.stack((packed,np.zeros_like(packed)),axis=1)
    return packed.astype('<u8').tobytes(),out


def dds(path, h, kind):
    n = len(h)
    block = kind!='r16'
    head = [124,0xa1007 if block else 0x2100f,n,n,
            max(1,n//4)**2*(16 if kind=='bc3' else 8) if block else n*2,
            0,n.bit_length()]+[0]*11
    head += [32,4,int.from_bytes(b'DX10','little'),0,0,0,0,0,0x401008,0,0,0,0]
    head += [dict(bc3=77,bc4=80,r16=56)[kind],3,0,1,0]
    with path.open('wb') as f:
        f.write(b'DDS '+struct.pack('<36I',*head))
        while True:
            # Encode zero exactly at code 128 / 32768, decoded as
            # (sample * maxCode - zeroCode) * SCALE / (zeroCode - 1).
            z = 128 if block else 32768
            v = (z+h*((z-1)/SCALE))/(2*z-1)
            if block:
                buf,y = bc4(v,kind=='bc3')
            else:
                i = np.rint(v*65535).astype('<u2')
                buf,y = i.tobytes(), i/65535.
            f.write(buf)
            if len(h)==n:
                reconstructed=(y*(2*z-1)-z)*(SCALE/(z-1))
            if len(h)==1:
                break
            h=h.reshape(len(h)//2,2,-1,2).mean((1,3))
    return reconstructed


def auxiliary(h):
    # Periodic, two metres per tile. V runs down and the exported bitangent
    # follows increasing V. Estimate cavity by the largest horizon in 8 rays.
    n=len(h)
    du,dv=[(np.roll(h,1,k)-np.roll(h,-1,k))*(n/4) for k in (1,0)]
    normal=np.stack([du,dv,np.ones_like(h)],axis=2)
    normal/=np.linalg.norm(normal,axis=2,keepdims=True)
    visibility=0
    for dx,dy in ((0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)):
        horizon=0
        for r in (1,2,4,8,16,32):
            slope=(np.roll(h,(dy*r,dx*r),(0,1))-h)*(n/(2*r*np.hypot(dx,dy)))
            horizon=np.maximum(horizon,slope)
        visibility+=1/(1+horizon*horizon)
    return normal,visibility/8


def compile_tile(out,name):
    a=np.load(out/(name+'.npy'))
    n=len(a)
    if a.shape!=(n,n) or n<16 or n&(n-1):
        raise ValueError('expected a square power-of-two projection')
    h=combine(a,None,np.ones_like(a))
    normal,ao=auxiliary(h)
    np.savez_compressed(out/(name+'-aux.npz'),normal=normal,cavity=ao.astype('f'))
    for k,pixels in [('normal',.5+.5*normal),('cavity',ao),('height',.5+.5*h/SCALE)]:
        im=Image.fromarray(np.rint(255*pixels).astype('u1'))
        im.thumbnail((384,384))
        im.save(out/f'{name}-{k}.png')
    for fmt in ['bc3','bc4','r16']:
        dst=out/f'{name}-{fmt}.dds'
        recon=dds(dst,h,fmt)
        err=np.abs(recon-h)*1000
        yield name,fmt,dst.stat().st_size-148,err.mean(),np.percentile(err,99),err.max()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path)
    out=p.parse_args().output
    with (out/'precision.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['material','format','mip_bytes','mae_mm','p99_mm','max_mm'])
        for name in ('Brick','FloorPlanks'):
            w.writerows(compile_tile(out,name))
