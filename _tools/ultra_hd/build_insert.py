"""Build static OGF4 chart meshes from JSON. Dimensions in metres."""
import argparse
import json
import struct
from collections import defaultdict
from pathlib import Path

import numpy as np
import shapely as sh
from insert_geometry import triangles


def chunk(k, data):
    return struct.pack('<II', k, len(data))+data


def export(parts):
    def header(x, kind):
        lo, hi = x.min(0), x.max(0)
        return chunk(1,struct.pack('<BBH10f',4,kind,0,*lo,*hi,*((lo+hi)*.5),np.linalg.norm(hi-lo)*.5))
    children = []
    positions = []
    for tex, faces in parts.items():
        vertices = []
        for face in faces:
            normal = np.cross(face[1]-face[0],face[2]-face[0])
            if normal[2]<0:
                face=face[::-1]
                normal=-normal
            normal /= np.linalg.norm(normal)
            # Rotate the tangent plane onto XY with the shortest rotation.
            # Keep the centroid fixed and the original one metre per repeat.
            center = face.mean(axis=0)
            for p in face:
                uv = p[:2] - (p[2]-center[2])*normal[:2]/(1+normal[2])
                vertices.append([*p,*normal,uv[0],-uv[1]])
        data = np.array(vertices,dtype='<f4')
        positions.append(data[:,:3])
        n = len(data)
        assert n < 65536
        child = header(data[:,:3],0)+chunk(2,tex.encode()+b'\0models\\model\0')
        child += chunk(3,struct.pack('<II',0x112,n)+data.tobytes())
        child += chunk(4,struct.pack('<I',n)+np.arange(n,dtype='<u2').tobytes())
        children.append(chunk(len(children),child))
    return header(np.vstack(positions),1)+chunk(9,b''.join(children))


def generate(spec):
    rng = np.random.default_rng(spec['seed'])
    parts = defaultdict(list)
    def strip(tex,a,b):
        for i in range(len(a)-1):
            parts[tex].extend([np.array([a[i],b[i],a[i+1]]),np.array([a[i+1],b[i],b[i+1]])])
    width,height = spec['size']
    if spec['shape']=='boards':
        # Crown and bevel each long edge. Ends taper back onto the donor.
        if 'seam_u' in spec:
            # Positions of painted joints in a repeat of the source image.
            # The donor supplies U at chart centre and dU/dx, including sign.
            u, slope = spec['u_at_center'], spec['du_dx']
            if not slope or not all(0 <= s < 1 for s in spec['seam_u']):
                raise ValueError('bad board UV calibration')
            spread = width/2 * abs(slope)
            cuts = [(s+j-u)/slope for s in spec['seam_u']
                    for j in range(int(np.floor(u-spread)),int(np.floor(u+spread))+1)]
            xs = [-width/2]+sorted(x for x in cuts if abs(x)<width/2)+[width/2]
            if min(np.diff(xs)) <= .010:
                raise ValueError('board too narrow for two bevels')
        else:
            xs = np.linspace(-width/2,width/2,spec['count']+1)
        prev = None
        for x0,x1 in zip(xs,xs[1:]):
            h = rng.uniform(.004,.006)
            for x,z in [(x0,0),(x0+.005,h),(x1-.005,h),(x1,0)]:
                row = [(x,-height/2,0),(x,-height/2+.01,z),(x,height/2-.01,z),(x,height/2,0)]
                if prev and x!=prev[0][0]:
                    strip(spec['wood'],prev,row)
                prev = row
    elif spec['shape']=='spall':
        t = np.arange(96)*np.pi/48
        noise = rng.uniform(-.07,.07,len(t))
        r = 1+.075*np.sin(5*t)+.05*np.cos(9*t)+.52*noise+.24*(np.roll(noise,-1)+np.roll(noise,1))
        x = width/2*r*np.cos(t)+.085*np.sin(t)
        y = height/2*r*np.sin(t)
        rim = np.column_stack([x,y])
        inner = rim*.84
        # Horizontal strips of recessed lath, the sloping edges expose the backing.
        levels = []
        for h in np.arange(-height*.7,height*.7,spec['pitch']):
            levels.extend([(h,-.061),(h+.014,-.061),(h+.019,-.035),(h+spec['pitch']-.004,-.035)])
        ys,zs = np.array(levels).T
        poly = sh.Polygon(inner)
        for j,(low,high) in enumerate(zip(ys,ys[1:])):
            piece = poly.intersection(sh.box(-width,low,width,high))
            for tri in triangles(piece):
                parts[spec['back' if j%4==0 else 'wood']].append(np.column_stack([tri,np.interp(tri[:,1],ys,zs)]))
        a,b,c=[],[],[]
        for i,p in enumerate(inner):
            delta = inner[(i+1)%len(inner)]-p
            fractions = (ys-p[1])/delta[1] if delta[1] else []
            for u in [0]+sorted(f for f in fractions if 0<f<1):
                q = p+delta*u
                a.append([*(q/.84),0])
                b.append([*(q*1.145),-.006])
                c.append([*q,np.interp(q[1],ys,zs)])
        strip(spec['plaster'],a+a[:1],b+b[:1])
        strip(spec['back'],b+b[:1],c+c[:1])
    else:
        raise ValueError(spec['shape'])
    return export(parts)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('recipe',type=Path)
    args=parser.parse_args()
    for item in json.loads(args.recipe.read_text())['inserts']:
        with (args.recipe.parent/item['ogf']).open('xb') as f:
            f.write(generate(item['generate']))
