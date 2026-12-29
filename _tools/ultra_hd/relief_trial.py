"""Build isolated HDM2 test fixtures. Inputs are read-only. No installation."""
import argparse
import json
from pathlib import Path
import struct

import numpy as np
from build_insert import chunk
from relief_maps import auxiliary, combine, dds, SCALE
from surface_mask import compile_mask


def sample(a, uv):
    fx,fy = (uv*len(a)-.5).T
    x,y = np.floor(fx).astype(int),np.floor(fy).astype(int)
    u,v = fx-x,fy-y
    def at(i,j):
        return a[(y+j)%len(a),(x+i)%len(a)]
    return (1-v)*((1-u)*at(0,0)+u*at(1,0))+v*((1-u)*at(0,1)+u*at(1,1))


def surface(item, height, step, damage=None):
    width,depth = item['size']
    nx,ny = [max(1,round(t/step)) for t in (width,depth)]
    x,y = np.meshgrid(np.linspace(-width/2,width/2,nx+1),np.linspace(-depth/2,depth/2,ny+1))
    xy = np.stack((x.ravel(),y.ravel()),1)
    uv = item['uv']+xy*[.5,-.5]
    distance = np.min(np.asarray(item['size'])/2-abs(xy),1)
    for cx,cy,r in item.get('contacts',[]):
        distance=np.minimum(distance,np.linalg.norm(xy-[cx,cy],axis=1)-r)
    w=np.clip(distance/.03,0,1)
    h=combine(sample(height,uv),None if damage is None else sample(damage,xy/item['size']+.5),w*w*(3-2*w))
    vertices=np.column_stack((xy,h,np.zeros_like(xy),np.ones_like(h),uv)).astype('<f4')
    if len(vertices)>65535:
        raise ValueError('subdivide chart before exporting')
    v=np.arange(x.size).reshape(x.shape)[:-1,:-1].reshape(-1,1)
    idx=(v+np.array([0,1,nx+2,0,nx+2,nx+1])).astype('<u2')
    p=vertices[:,:3]
    lo,hi=p.min(0),p.max(0)
    out=chunk(1,struct.pack('<BBH10f',4,0,0,*lo,*hi,*((lo+hi)/2),np.linalg.norm(hi-lo)/2))
    out+=chunk(2,item['source'].replace('/','\\').encode()+b'\0models\\model\0')
    out+=chunk(3,struct.pack('<II',0x112,len(vertices))+vertices.tobytes())
    out+=chunk(4,struct.pack('<I',idx.size)+idx.tobytes())
    return out


def control_mesh(item, h, variant, step, damage=None):
    # TES must be the only displacement on B. A displaced cage gives
    # neighbouring faces different extrusion axes and opens cracks.
    cage=h if variant=='D' else np.zeros_like(h)
    pitch=dict(A=10.,B=.08,D=step)[variant]
    return surface(item,cage,pitch,damage if variant=='D' else None)


def trial_sections(manifest):
    # Embedded masks select their library profile by texture. Remove unrelated
    # replacement masks too, or they inherit the test displacement off camera.
    for section in manifest.split('[')[1:]:
        keys = {line.partition('=')[0].strip() for line in section.splitlines()[1:]}
        if 'mask' not in keys and section.partition(']')[0] not in ('refuge_floor', 'window_corner'):
            yield '[' + section


def export(args):
    from hd_materials import write
    root=args.out
    root.mkdir(parents=True,exist_ok=True)
    manifest=args.manifest.read_text()
    # The two new selections own these leaves during this stand-only trial.
    # Remove existing placements from the generated copy only.
    kept=list(trial_sections(manifest))
    lib=args.library.read_text().rstrip()+'\n'
    for item in json.loads(args.recipe.read_text()):
        k=item['key']
        h=np.load(args.maps/(item['tile']+'.npy'))
        if args.encoding!='float':
            if args.variant!='D':
                raise ValueError('format comparison uses offline geometry D')
            # Test actual positions and slopes reconstructed from each format.
            # These DDS files are inputs to the baker only, not runtime bindings.
            h=dds(root/(k+'-'+args.encoding+'.dds'),h,args.encoding)
        normal,cavity=auxiliary(h)
        title='Trial'+k
        scale=2*SCALE if args.variant=='A' else 0.
        option = " trial_relief .02" if args.variant=="B" else ""
        lib+=f"{title} {item['source']} 2 {item['roughness']} 0 {scale} 0 0 0 0 0 0{option}\n"
        # Equal fine detail. For D the raster already contains the macro slope.
        # Remove the interpolated low-frequency gradient to avoid doubling it.
        if args.variant=='D':
            cells=round(2/args.pitch)
            grid=np.arange(cells)/cells
            anchor=np.array(item['uv'])-np.array(item['size'])/4
            coarse=sample(h,np.stack(np.meshgrid(grid,grid),-1).reshape(-1,2)+anchor).reshape(cells,cells)
            u=(np.arange(len(h))+.5)/len(h)
            low=sample(coarse,np.stack(np.meshgrid(u,u),-1).reshape(-1,2)-anchor+.5/cells)
            normal,_=auxiliary(h-low.reshape(h.shape))
        stem=root/title.lower()
        write(Path(str(stem)+'_n.dds'),normal,True)
        ones=np.ones_like(h)
        write(Path(str(stem)+'_orm.dds'),np.stack([cavity,.5*ones,ones,0*ones],2))
        if args.variant=='B':
            # A texel of dead band keeps bilinear samples exactly neutral on
            # the cut even when packed UVs differ from source floats.
            uv=(np.arange(len(h))+.5)/len(h)
            xy=(np.stack(np.meshgrid(uv,uv),-1)-item['uv'])*[2,-2]
            dist=np.min(np.asarray(item['size'])/2-abs(xy),axis=2)
            for cx,cy,r in item.get('contacts',[]):
                dist=np.minimum(dist,np.linalg.norm(xy-[cx,cy],axis=2)-r)
            w=np.clip((dist-2/len(h))/.03,0,1)
            unique=None
            if 'damage' in item:
                field=np.load(args.recipe.parent/item['damage'])
                unique=sample(field,(xy/item['size']+.5).reshape(-1,2)).reshape(h.shape)
            h=combine(h,unique,w*w*(3-2*w))
        unit=(128+127*h/SCALE)/255

        write(Path(str(stem)+'_h.dds'),np.stack([unit,0*ones,ones,unit],2))
        item['planar_control'] = args.variant=='B'
        item['ogf']=k+'.ogf'
        damage=np.load(args.recipe.parent/item['damage']) if 'damage' in item else None
        (root/item['ogf']).write_bytes(control_mesh(item,h,args.variant,args.pitch,damage))
        recipe=dict(regions=[dict(texture=item['donor'].replace('/','\\'),normal=item['normal'],
             min=(np.array(item['origin'])-6).tolist(),max=(np.array(item['origin'])+6).tolist())],inserts=[item])
        (root/(k+'.hdmask')).write_bytes(compile_mask(args.level,recipe,root))
        kept.append(f'\n[trial_{k}]\nmode = REPLACE\nmask = {k}\n')
    (root/'level.hddecor').write_text(''.join(kept))
    (root/'library.txt').write_text(lib)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ('level','manifest','library','maps','out'):
        parser.add_argument(key,type=Path)
    parser.add_argument('variant',choices=['A','B','D'])
    parser.add_argument('--recipe',type=Path,default=Path(__file__).with_name('relief_room.json'))
    parser.add_argument('--encoding',choices=['float','bc3','bc4','r16'],default='float')
    parser.add_argument('--pitch',type=float,default=.01)
    export(parser.parse_args())
