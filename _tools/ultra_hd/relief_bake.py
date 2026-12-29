"""Blender -b --factory-startup -t 4 -P relief_bake.py -- OUTPUT [resolution].

Build the actual high surfaces and project them along +Z in local coordinates.
No texture samples are used. The artist's layout guides are in pixels of the
360 px contact sheet, row zero at the top. Output is a 2 m repeat, float metres.
"""
import math
from pathlib import Path
import random
import sys

import bpy
from mathutils.bvhtree import BVHTree
import numpy as np


# Manually traced joint positions on ston_bricks10 and wood_plank7.
COURSES = [10, 32, 55, 78, 100, 123, 145, 167, 190, 214, 237, 259, 282, 305, 327, 348, 370]
JOINTS = [
    [8, 49, 104, 151, 193, 233, 271, 315],
    [28, 73, 119, 164, 206, 249, 296, 340],
    [9, 52, 93, 139, 183, 227, 276, 321],
    [22, 61, 109, 151, 200, 244, 290, 337],
    [4, 53, 91, 138, 181, 230, 273, 318],
    [32, 72, 112, 152, 191, 232, 273, 314, 353],
    [15, 54, 102, 145, 192, 231, 271, 305, 339],
    [28, 68, 108, 150, 189, 232, 268, 309, 349],
    [7, 50, 88, 128, 172, 212, 254, 297, 335],
    [29, 65, 106, 151, 193, 232, 273, 312, 350],
    [12, 46, 84, 123, 166, 211, 252, 294, 336],
    [19, 57, 100, 140, 182, 222, 263, 302, 342],
    [7, 50, 88, 129, 170, 210, 253, 296, 335],
    [25, 64, 106, 148, 188, 231, 270, 310, 349],
    [8, 50, 93, 136, 176, 216, 258, 299, 338],
    [28, 72, 114, 154, 196, 239, 281, 323],
]
PLANKS = [17, 63, 114, 165, 221, 275, 329, 377]


def layout(wood):
    if wood:
        for l, r in zip(PLANKS, PLANKS[1:]):
            yield l, r, 0, 360
    else:
        for top, bottom, row in zip(COURSES, COURSES[1:], JOINTS):
            for l, r in zip(row, row[1:] + [row[0]+360]):
                yield l, r, top, bottom


def build(wood):
    rng = random.Random(610 if wood else 611)
    verts, quads = [], []
    # Bevel cross section. Coordinates run from the centreline of the
    # mortar or gap to the face. The same bottom plane joins all pieces.
    section = ([(0, -.009), (.0017, -.009), (.0025, -.0025), (.005, -.0005), (.008, 0)]
               if wood else [(0, -.011), (.003, -.011), (.0045, -.006), (.007, -.002), (.012, 0)])

    def axis(length, bevel, steps):
        edge = [p for p, _ in section] if bevel else [0]
        return edge + [edge[-1]+(length-2*edge[-1])*j/steps for j in range(1, steps)] + [
            length-t for t in reversed(edge)]

    for left, right, top, bottom in layout(wood):
        width, height = (right-left)/180, (bottom-top)/180
        xs, ys = axis(width, True, 26), axis(height, not wood, 128 if wood else 12)
        phase = rng.random()*math.tau
        lip = rng.uniform(-.0002, .0002) if wood else rng.uniform(-.001, .003)
        chips = [(rng.random()*width, rng.choice([0, height]), rng.uniform(.008,.025))
                 for _ in range(0 if wood else 3)]
        block = []
        for y in ys:
            for x in xs:
                dist = min(x, width-x) if wood else min(x, width-x, y, height-y)
                dz = next((z for d, z in section if abs(dist-d)<1.e-7), 0.)
                weight = min(1., dist/section[-1][0])
                if wood:
                    detail = .00030*math.sin(32*x+phase)*math.cos(math.pi*y)
                    detail += .00012*math.sin(145*x+phase+.65*math.sin(3*math.pi*y))
                else:
                    detail = .00065*math.cos(43*x+phase)*math.sin(57*y)+rng.uniform(-.00045,.00045)
                    for cx, cy, size in chips:
                        detail -= .006*max(0, 1-math.hypot(x-cx,y-cy)/size)
                z = max(section[0][1], dz+weight*(lip+detail))
                block.append((left/180+x, 2-top/180-y, z))
        for dx in ([0,-2] if right > 360 else [0]):
            for dy in ([0,2] if bottom > 360 else [0]):
                start = len(verts)
                verts.extend((x+dx,y+dy,z) for x,y,z in block)
                stride = len(xs)
                for j in range(len(ys)-1):
                    for i in range(stride-1):
                        k = start+j*stride+i
                        quads.append((k,k+stride,k+stride+1,k+1))
    name = 'FloorPlanks' if wood else 'Brick'
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], quads)
    mesh.update()
    obj = bpy.data.objects.new(name,mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def bake(obj, resolution, out):
    mesh = obj.data
    tree = BVHTree.FromPolygons([v.co for v in mesh.vertices], [tuple(p.vertices) for p in mesh.polygons])
    samples = np.empty((resolution,resolution),dtype='<f4')
    uv = (np.arange(resolution)+.5)*2/resolution
    for j,y in enumerate(uv):
        for i,x in enumerate(uv):
            loc, _, _, _ = tree.ray_cast((x,2-y,.05),(0,0,-1),.1)
            if loc is None:
                raise RuntimeError(f'hole at {i},{j}')
            samples[j,i] = loc.z
    np.save(out/(obj.name+'.npy'),samples)
    print(obj.name, len(mesh.polygons), 'quads, metres', samples.min(), samples.max())


if __name__ == '__main__':
    args=sys.argv[sys.argv.index('--')+1:]
    out=Path(args[0])
    out.mkdir(exist_ok=True,parents=True)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for wood in (False,True):
        bake(build(wood),int(args[1]) if len(args)>1 else 1024,out)
    bpy.ops.wm.save_as_mainfile(filepath=str(out/'relief.blend'))
