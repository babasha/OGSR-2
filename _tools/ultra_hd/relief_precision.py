"""CPU grazing-light diagnostic, not a capture of the Vulkan renderer.
Project an orthographic image of each decoded height field. Use one light,
constant diffuse reflectance and self-shadow from the same field.
"""
from pathlib import Path
import argparse
import numpy as np
from PIL import Image, ImageDraw
from relief_maps import auxiliary, dds


def shade(h, angle=12.):
    step=2/len(h)
    n,_=auxiliary(h)
    slope=np.tan(np.deg2rad(angle))
    light=np.array([-1.,0.,slope])
    diffuse=np.maximum(0,n@(light/np.linalg.norm(light)))
    for i in range(1,1+int(np.ptp(h)/(step*slope))):
        occluder=np.roll(h,i,axis=1)
        diffuse[occluder>h+step*slope*i]=0
    return Image.fromarray(np.rint(np.clip(diffuse,0,1)**(1/2.2)*255).astype('u1'))


def sheet(root, name, crop):
    h=np.load(root/(name+'.npy'))
    w,hp=crop[2]-crop[0],crop[3]-crop[1]
    image=Image.new('L',(w*4,hp+32))
    for i,fmt in enumerate(['float','bc3','bc4','r16']):
        field=h if fmt=='float' else dds(root/f'{name}-{fmt}.dds',h,fmt)
        image.paste(shade(field).crop(crop),(i*w,32))
        ImageDraw.Draw(image).text((i*w+5,7),f'{name} / {fmt} / CPU 12 deg',255)
    image.save(root/(name+'-precision.png'))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root',type=Path)
    args=parser.parse_args()
    for surface in ('Brick','FloorPlanks'):
        sheet(args.root,surface,(240,432,560,704))
