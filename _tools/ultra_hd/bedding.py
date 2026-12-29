"""Static-only bedding exporter. Keep original meshes and pivots for legacy HD."""
from pathlib import Path
import struct

import numpy as np
from refuge_rt import chunks, pack, proxy


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-14)


def clearance(lower, upper):
    """Maximum upward translation until separation of each pair of triangles.

    The projections of both triangles must overlap on every separating axis.
    Include horizontal edge normals to reject disjoint coplanar triangles.
    """
    lo, hi = lower.min(1), lower.max(1)
    i, j = np.where(((lo[:, None, [0, 2]] <= upper.max(1)[:, [0, 2]]) &
                     (hi[:, None, [0, 2]] >= upper.min(1)[:, [0, 2]])).all(-1))
    a, b = lower[i], upper[j]
    ea, eb = (np.roll(x, 1, 1) - x for x in (a, b))
    normals = np.stack([np.cross(e[:, 0], e[:, 1]) for e in (ea, eb)], 1)
    cross = np.cross(ea[:, :, None], eb[:, None]).reshape(len(i), 9, 3)
    horiz = np.cross(np.concatenate([ea, eb], 1), [0., 1., 0.])
    axes = unit(np.concatenate([normals, cross, horiz], 1))
    axes *= np.where(axes[:, :, 1:2] < 0, -1., 1.)
    aa, bb = (axes @ x.transpose(0, 2, 1) for x in (a, b))
    ymin = aa.min(2) - bb.max(2)
    ymax = aa.max(2) - bb.min(2)
    vy = axes[:, :, 1]
    vertical = vy > 1e-10
    valid = (vertical | ((ymin <= 1e-9) & (ymax >= -1e-9))).all(1)
    start = np.where(vertical, ymin / np.maximum(vy, 1e-10), -np.inf).max(1)
    end = np.where(vertical, ymax / np.maximum(vy, 1e-10), np.inf).min(1)
    valid &= start <= end + 1e-8
    return j[valid], end[valid]


def smooth(vertices, faces, angle=68):
    """Angle-limited weld in position space, preserving split UVs and hard hems."""
    p = vertices[:, :3].astype(float)
    xyz = p[faces]
    area = np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0])
    normals = np.zeros_like(p)
    for k in range(3):
        np.add.at(normals, faces[:, k], area)
    ref = unit(normals)
    groups = {}
    for i, point in enumerate(p):
        groups.setdefault(tuple(point), []).append(i)
    for g in groups.values():
        mask = ref[g] @ ref[g].T >= np.cos(np.deg2rad(angle))
        vertices[g, 3:6] = unit(mask @ normals[g])
    n = vertices[:, 3:6].astype(float)
    # Original top faces wind down. Keep index order for culling, supply
    # outward shading normals on the top sheet. Hems use a separate UV chart.
    top = np.abs(ref[:, 1]) > 1e-6
    n[top & (ref[:, 1] < 0)] *= -1
    vertices[:, 3:6] = n
    t = vertices[:, 6:9]
    t[:] = unit(t - (t*n).sum(1)[:, None]*n)
    b = np.cross(n, t)
    vertices[:, 9:12] = b * np.where((b*vertices[:, 9:12]).sum(1) < 0, -1., 1.)[:, None]
    if not np.allclose(np.linalg.norm(vertices[:, 3:12].reshape(-1, 3), axis=1), 1, atol=1e-4):
        raise ValueError("degenerate fabric frame")


class Model:
    def __init__(self, path, origin):
        self.origin = origin
        self.root = dict(chunks(path.read_bytes()))
        self.parts = [dict(chunks(data)) for _, data in chunks(self.root[9])]
        self.vertices = [np.frombuffer(p[3], '<f4', offset=8).reshape(-1, 15).copy() for p in self.parts]
        self.faces = [np.frombuffer(p[4], '<u2', offset=4).reshape(-1, 3) for p in self.parts]

    def tris(self, first=0):
        return np.vstack([p[t, :3] for p, t in zip(self.vertices[first:], self.faces[first:])]) + self.origin

    def save(self, path):
        def bounds(chunk, points):
            lo, hi = points.min(0), points.max(0)
            return chunk[:4] + struct.pack('<10f', *lo, *hi, *((hi+lo)/2), np.linalg.norm(hi-lo)/2)
        for p, v in zip(self.parts, self.vertices):
            p[1] = bounds(p[1], v[:, :3])
            p[3] = p[3][:8] + v.tobytes()
        self.root[1] = bounds(self.root[1], np.vstack(self.vertices)[:, :3])
        self.root[9] = pack((i, pack(p.items())) for i, p in enumerate(self.parts))
        path.write_bytes(pack(self.root.items()))


def drape(cot, throw, spec):
    lower = cot.tris(spec['first_contact'])
    upper = throw.tris()
    indices, lift = clearance(lower, upper)
    print('interfering pairs before', (lift > 0).sum(), 'maximum overlap mm', lift.max()*1000)
    # The hanging part needs separation along the horizontal normal.
    # Vertical-only projection would pull the hem up by nearly 15 cm.
    for v in throw.vertices:
        axis, start, extent, shift = spec['hem']
        v[:, axis] -= shift * np.clip((-v[:, axis] - start) / extent, 0, 1)
    upper = throw.tris()
    indices, lift = clearance(lower, upper)
    # Move the piping with the sheet using a continuous displacement envelope.
    # Every vertex of an offending face gets at least the required separation.
    hit = lift > -.002
    anchors = upper[indices[hit]].reshape(-1, 3)
    heights = np.repeat(lift[hit] + .002, 3)
    for v in throw.vertices:
        for start in range(0, len(v), 64):
            batch = v[start:start+64, :3]
            delta = batch[:, None] + throw.origin - anchors
            distance = np.linalg.norm(delta, axis=2)
            batch[:, 1] += np.maximum(0, heights - .32*distance).max(1, initial=0)
    _, after = clearance(lower, throw.tris())
    print('minimum vertical gap mm', -after.max()*1000)
    if after.max() > -.0019:
        raise ValueError("cloth clearance failed")
    for obj, parts in zip((cot, throw), spec["smooth"], strict=True):
        for k in parts:
            smooth(obj.vertices[k], obj.faces[k], spec.get("angle", 68))


def export(root, target, placements, spec):
    models = []
    for key in spec["placements"]:
        row = placements[key]
        if any(float(x) for x in row.get("rotation","0,0,0").split(",")):
            raise ValueError("cloth clearance requires axis-aligned placements")
        models.append(Model(root/(row["legacy_mesh"]+".ogf"),
                            np.array([float(x) for x in row["position"].split(",")])))
    drape(*models, spec)
    for model, key in zip(models, spec["placements"]):
        for part in model.parts:
            base, rest = part[2].split(bytes(1), 1)
            if base.decode() in spec["replace"]:
                part[2] = spec["replace"][base.decode()].encode()+bytes(1)+rest
        out = target/(placements[key]["mesh"]+".ogf")
        out.parent.mkdir(parents=True, exist_ok=True)
        model.save(out)


def check_proxies(target, placements, spec):
    models = []
    for key in spec["placements"]:
        row = placements[key]
        models.append(Model(target/(row["rt_proxy"]+".ogf"),
                            np.array([float(x) for x in row["position"].split(",")])))
    _, overlap = clearance(models[0].tris(spec["first_contact"]), models[1].tris())
    if overlap.max() >= 0:
        raise ValueError("RT cloth intersection")
