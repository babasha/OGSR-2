"""Project packed HDM2 replacement geometry at recorded camera matrices.
Areas use full projected triangles with at least one vertex inside the view.
No occlusion, antialiasing, or estimates of tessellator output.
"""
import argparse
import csv
from pathlib import Path
import struct
import numpy as np
from surface_mask import digest


def inserted(blob):
    magic, count, flags=struct.unpack_from('<4sII',blob)
    if (magic,flags)!=(b'HDM2',0) or digest(blob[:-8])!=struct.unpack_from('<Q',blob,len(blob)-8)[0]:
        raise ValueError('mask version or checksum')
    pos=12
    for _ in range(count):
        _,_,_,n=struct.unpack_from('<QIII',blob,pos)
        pos+=20+4*n
        batches,=struct.unpack_from('<I',blob,pos)
        pos+=4
        for _ in range(batches):
            size,=struct.unpack_from('<I',blob,pos)
            pos+=4+size
            nv,ni=struct.unpack_from('<II',blob,pos)
            pos+=8
            xyz=np.ndarray((nv,3),'<f4',blob,pos,(32,4))
            pos+=32*nv
            ids=np.frombuffer(blob,'<u2',ni,pos).reshape(-1,3)
            pos+=2*ni
            if size:
                yield xyz,ids
    if pos!=len(blob)-8:
        raise ValueError('mask length')


def measure(xyz,ids,view,width,height,fov):
    q=np.column_stack((xyz,np.ones(len(xyz))))@view
    uv=q[:,:2]/np.maximum(q[:,2,None],1.e-9)*(height*.5/np.tan(np.radians(fov*.5)))
    visible=(q[:,2]>.05)&(abs(uv[:,0])<width/2)&(abs(uv[:,1])<height/2)
    tri=uv[ids[visible[ids].any(1)&(q[ids,2]>.05).all(1)]]
    e,f=(tri[:,1]-tri[:,0]),(tri[:,2]-tri[:,0])
    area=.5*abs(e[:,0]*f[:,1]-e[:,1]*f[:,0])
    return [len(area)]+[round(100*(area<t).mean(),3) if len(area) else '' for t in (1,2,4)]


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('directory',type=Path)
    p.add_argument('demos',nargs='+',type=Path)
    p.add_argument('--width',type=int,default=2544)
    p.add_argument('--height',type=int,default=1353)
    p.add_argument('--vertical-fov',type=float,default=67.5)
    args=p.parse_args()
    with (args.directory/'geometry.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow('mask control_or_raster camera vb_ib_bytes triangles in_view pct_lt1 pct_lt2 pct_lt4'.split())
        for mask in sorted(args.directory.glob('*.hdmask')):
            for pts,indices in inserted(mask.read_bytes()):
                for demo in args.demos:
                    view=np.fromfile(demo,'<f4',16).reshape(4,4)
                    w.writerow([mask.stem,args.directory.name,demo.stem,32*len(pts)+indices.nbytes,len(indices),
                                *measure(pts,indices,view,args.width,args.height,args.vertical_fov)])
