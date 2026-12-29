"""Bake the Cordon village service lines. Run with Python + numpy from any directory.

Uses only procedural tubes and references to existing game materials.
Place the three meshes at ORIGIN in l01_escape/level.decor, without rotation.
"""
from pathlib import Path
from struct import pack
from math import ceil, sin, cos, tau
import numpy as np

ORIGIN = np.array([-205., -20., -145.])
DEST = Path(__file__).resolve().parents[1] / 'mod_overrides/gunslinger/gamedata/meshes/rookie_grid'


def chunk(kind, data):
    return pack('<II', kind, len(data)) + data


class Mesh:
    def __init__(self, material):
        self.material = material
        self.vertices = []
        self.indices = []

    def tube(self, start, end, radius, sag=0., sides=8):
        a, b = np.array(start, float), np.array(end, float)
        length = np.linalg.norm(b - a)
        segments = max(4, ceil(length * 1.6)) if sag else 1
        across = np.cross(b - a, [0, 1, 0])
        if np.linalg.norm(across) < 1e-6:
            across = np.array([1., 0., 0.])
        across /= np.linalg.norm(across)
        base = len(self.vertices)
        for i in range(segments + 1):
            t = i / segments
            center = a + (b - a) * t - ORIGIN
            center[1] -= sag * 4 * t * (1 - t)
            tangent = b - a
            tangent[1] -= 4 * sag * (1 - 2 * t)
            up = np.cross(tangent / np.linalg.norm(tangent), across)
            for j in range(sides + 1):
                phi = tau * j / sides
                normal = across * cos(phi) + up * sin(phi)
                self.vertices.append((*list(center + normal * radius), *normal, j / sides, t * length / 2))
                if j < sides and i < segments:
                    k = base + i * (sides + 1) + j
                    q = k + sides + 1
                    self.indices.extend((k, k + 1, q, q, k + 1, q + 1))
        for j in range(1, sides - 1):
            k = base + segments * (sides + 1)
            self.indices.extend((base, base+j+1, base+j, k, k+j, k+j+1))

    def save(self, name):
        v = np.array(self.vertices, dtype='<f4')
        lo, hi = v[:, :3].min(axis=0), v[:, :3].max(axis=0)
        assert len(v) < 65536 and np.isfinite(v).all() and max(self.indices) < len(v)
        # OGF v4, MT_NORMAL, standalone XYZ | NORMAL | TEX1 with 16-bit indices.
        header = pack('<BBH10f', 4, 0, 0, *lo, *hi, *((lo + hi) / 2), np.linalg.norm(hi - lo) / 2)
        texture = self.material.encode('ascii') + b'\0models\\model\0'
        data = chunk(1, header) + chunk(2, texture)
        data += chunk(3, pack('<II', 0x112, len(v)) + v.tobytes())
        data += chunk(4, pack('<I', len(self.indices)) + np.array(self.indices, dtype='<u2').tobytes())
        (DEST / (name + '.ogf')).write_bytes(data)


def build():
    wood = Mesh(r'wood\wood_stolb')
    line = Mesh(r'crete\crete_stanc_black')
    metal = Mesh(r'mtl\mtl_rusty_0')

    def pole(x, ground, z, top):
        wood.tube((x, ground - .22, z), (x, top + .14, z), .103, sides=12)
        wood.tube((x, top - .20, z - .61), (x, top - .20, z + .61), .078, sides=6)
        for side in (-1, 1):
            pin = z + side * .4
            metal.tube((x, top - .66, z), (x, top - .23, pin), .025)
            metal.tube((x, top - .17, pin), (x, top + .07, pin), .039)
            for h in (-.08, .015):
                line.tube((x, top + h, pin), (x, top + h + .045, pin), .073)
        return x, top, z

    def span(a, b, sag):
        for offset in (-.4, .4):
            d = np.array([0, 0, offset])
            line.tube(a + d, b + d, .028, sag)

    # Battery station, two branches along the road.
    hub = pole(-206.00, -20.53, -149.50, -14.65)
    kitchen = pole(-212.64, -20.1, -142.02, -14.58)
    west = pole(-226.42, -20., -141.66, -14.89)
    south = pole(-212.25, -20.35, -152.81, -14.8)
    east = pole(-185.43, -20.14, -142.28, -14.71)
    garden = pole(-179.25, -20.28, -152.27, -14.83)
    span(hub, kitchen, .73)
    span(kitchen, west, .61)
    span(kitchen, south, .48)
    span(hub, east, .56)
    span(east, garden, .56)
    # North house. Seat the turbine across the ridge and brace both slopes.
    mast = (-191.4, -12.42, -134.25)
    collar = (mast[0], -10.08, mast[2])
    metal.tube((-192.55, -12.48, mast[2]), (-190.25, -12.48, mast[2]), .10)
    metal.tube((mast[0], -10.15, mast[2]), (mast[0], -10.01, mast[2]), .155)
    for x in (-192.35, -190.45):
        ridge = (x, -12.48, mast[2])
        for z, y in ((-135.50, -13.54), (-133.00, -13.45)):
            foot = (x, y, z)
            metal.tube(ridge, foot, .067)
            metal.tube(foot, collar, .038)
    # Feed the existing north service mast from the fixed side of the turbine.
    line.tube((-191.49, -10.08, -134.31), (-192.5, -14.90, -138.25), .028, .18)
    line.tube((-205.88,-20.076,-149.50), (-205.88,-14.65,-149.50), .032)
    line.tube((-205.88,-20.076,-149.50), (-205.38,-20.106,-149.69), .028, .12)

    def service(source, x, z, y, start, drops):
        # A short riser fixed through the eaves, with a separate thinner house lead.
        metal.tube((x, start, z), (x, y + .1, z), .046)
        line.tube((x, y - .12, z), (x, y + .04, z), .078)
        a, b, c = source
        line.tube((a, b, c + (.4 if z > c else -.4)), (x, y, z), .024, .37)
        for target in drops:
            line.tube((x, start, z), target, .017)

    service(west, -237.0,-152.45,-15.35,-16.92,[(-240,-16.99,-154.1)])
    service(south,-220.12,-157.8,-15.0,-17.35,[(-220.4,-17.4,-158.25)])
    service(south,-205.45,-157.14,-15.42,-16.98,[(-203.18,-17.02,-158.48)])
    service(garden,-177.75,-158.4,-15.02,-17.12,[(-173.58,-17.32,-163.6),(-178.62,-17.32,-163.68)])
    service(hub,-192.5,-138.25,-14.9,-16.8,[(-191.2,-16.87,-136.85),(-191.0,-16.87,-131.0)])
    service(west,-225.55,-132.76,-15.4,-16.18,[(-224.05,-16.21,-132.73)])
    # Detour east of the stairwell, then branch above the cellar vaults.
    feed = [(-212.52,-14.58,-142.02), (-212.52,-20.5,-142.02),
            (-209.43,-20.5,-141.2), (-209.43,-20.16,-137.5),
            (-209.43,-20.16,-127.55), (-209.43,-20.16,-125.5),
            (-211.08,-20.16,-125.5), (-211.08,-20.56,-125.5)]
    for start, end in zip(feed, feed[1:]):
        line.tube(start, end, .025)
    line.tube(feed[4], (-209.43,-19.96,-127.55), .02)
    line.tube((-209.43,-19.96,-127.55), (-208.22,-19.96,-127.55), .02)
    line.tube((-208.22,-19.96,-127.55), (-208.22,-20.08,-127.55), .02)
    for x,y,z in (kitchen,south,hub):
        metal.tube((x,y-1.05,z), (x,y-1.05,z-.86), .036)
        metal.tube((x,y-1.51,z), (x,y-1.05,z-.65), .024)
        line.tube((x,y,z-.4), (x,y-1.05,z-.86), .023)
    DEST.mkdir(parents=True, exist_ok=True)
    for mesh, name in ((wood,'posts'),(metal,'brackets'),(line,'wires')):
        mesh.save(name)


if __name__ == '__main__':
    build()
