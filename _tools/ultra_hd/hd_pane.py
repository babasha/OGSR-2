"""Bake static panes in local metres. Face UV gives distances to the two frame
edges at the root of a shard. Values U >= 0.94 are reserved for the cut rim.
Run with the exported window recipe and the destination mesh directory.
"""
import argparse
import json
from pathlib import Path
import struct

import numpy as np


def bake(cells, texture):
    geo = []
    def face(pts, ref, edge=False):
        f = np.asarray(pts)
        for i in range(2, len(f)):
            p = f[[0, i-1, i]]
            n = np.cross(*np.diff(p, axis=0))
            if np.linalg.norm(n) < 1.e-10:
                raise ValueError("zero-area pane")
            if n @ ref < 0:
                n = -n
                p = p[::-1]
            n /= np.linalg.norm(n)
            for v in p:
                uv = np.abs(v[:2] - org[:2])
                uv = np.minimum(uv, np.abs([sx,sy]-uv))
                if edge:
                    uv = np.array([.961,.5]) + np.array([[.022,.0],[.011,.36],[.0,.007]])[len(geo)%3]
                elif uv[0] >= .94:
                    raise ValueError("subdivide pane or remap frame UV")
                geo.append([*v, *n, *uv])

    for x, y, sx, sy, segments in cells:
        if min(sx, sy) <= 0:
            raise ValueError("nonpositive window size")
        for side, start, end, reach, style in segments:
            if not (0 <= start < end <= 1 and 0. < reach <= .25):
                raise ValueError("shard lies outside the permitted band")
            vertical = side in ('L', 'R')
            along = sy if vertical else sx
            origin = [x + (sx if side == 'R' else 0), y + (sy if side == 'T' else 0), 0.]
            inward = {'T': (0,-1,0), 'B': (0,1,0), 'L': (1,0,0), 'R': (-1,0,0)}[side]
            inward = np.array(inward, float)
            tangent = np.array([0,1,0] if vertical else [1,0,0],float)
            org = np.array(origin)
            # Convex fans, buried edge inside the glazing rebate.
            profile = {
                'tip': [(.69,1)],
                'slant': [(.84,.61),(.28,1)],
                'curve': [(.87,.56),(.73,.81),(.54,.96),(.32,1),(.21,.88)],
                'cut': [(.91,.81),(.44,1),(.23,.74)],
                'arc': [(.68,1),(.37,.82),(.13,.53)]
            }[style]
            profile = [(1.,-.002)] + [(u, v*reach*sx) for u,v in profile] + [(0.,-.002)]
            path = np.array([org + tangent*((start+u*(end-start))*along) + inward*z for u,z in profile])
            path2 = path + [0,0,.0027]
            face(path,[0,0,-1])
            face(path2,[0,0,1])
            for i in range(1,len(path)):
                t, v0, u1, v1 = path[i-1], path[i], path2[i], path2[i-1]
                face([t,v0,u1,v1],(v0+t)*.5-path.mean(0),edge=True)
                # A chipped 0.25 mm bevel; both sides catch light.
                mid = path.mean(0)
                k = min(.06,.00025/max(.001,np.linalg.norm(t-mid)))
                b1, b2 = t+(mid-t)*k, v0+(mid-v0)*k
                bevel = np.array([t,v0,b2,b1])
                face(bevel-[0,0,.00008],[0,0,-1],edge=True)
                face(bevel+[0,0,.00278],[0,0,1],edge=True)
    points = np.asarray(geo, '<f4')
    if not len(points) or len(points) > 65535:
        raise ValueError("pane exceeds static mesh limits or is empty")

    def chunk(k, data):
        return struct.pack('<II', k, len(data)) + data

    points, order = np.unique(points, axis=0, return_inverse=True)
    lo, hi = points[:,:3].min(0), points[:,:3].max(0)
    head = struct.pack('<BBH10f',4,0,0,*lo,*hi,*((lo+hi)/2),np.linalg.norm(hi-lo)/2)
    return (chunk(1, head)
            + chunk(2, texture.encode('ascii') + b'\0models\\hd_glass\0')
            + chunk(3, struct.pack('<II',0x112,len(points)) + points.tobytes())
            + chunk(4, struct.pack('<I',order.size) + order.astype('<u2').tobytes()))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('recipe', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    spec = json.loads(args.recipe.read_text(encoding='utf8'))
    args.output.mkdir(parents=True, exist_ok=True)
    for name, cells in spec['windows'].items():
        if not name.isidentifier():
            parser.error("invalid mesh name")
        (args.output / (name + '.ogf')).write_bytes(bake(cells, spec['texture']))
