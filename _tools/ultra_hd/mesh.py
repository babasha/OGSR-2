"""One-bone OGF primitives. Call save once per independently culled mesh."""

import math
import random
import struct as st
from pathlib import Path

import numpy as np


def chunks(d):
    i = 0
    while i < len(d):
        key, n = st.unpack_from("<II", d, i)
        if key & 0x80000000 or i + 8 + n > len(d):
            raise ValueError("Invalid OGF chunk")
        yield key, d[i + 8 : i + 8 + n]
        i += 8 + n


def chunk(i, d):
    return st.pack("<II", i, len(d)) + d


def mk(c):
    return b"".join(chunk(i, d) for i, d in c.items())


def geo(cc):
    a = np.frombuffer(cc[3][8:], "<f4").reshape(-1, 15)
    idx = np.frombuffer(cc[4][4:], "<u2")
    if 6 in cc:
        off, num, _n = st.unpack_from("<IHH", cc[6], 20)
        idx = idx[off : off + num * 3]
    return a, idx.reshape(-1, 3)


rng = random.Random(240)


def unit(x):
    return x / np.linalg.norm(x)


def face(k, pts, normal, uv=None):
    p = np.array(pts, float)
    n = np.cross(p[1] - p[0], p[2] - p[0])
    if np.linalg.norm(n) < 1e-9:
        return
    n = unit(n)
    if uv is None:
        t = unit(p[1] - p[0])
        b = np.cross(n, t)
        uv = (p - p[0]) @ np.array([t, b]).T * 0.57 + np.array(
            [rng.random(), rng.random()]
        ) * 0.6
    if n @ normal < 0:
        n = -n
        p = p[::-1]
        uv = uv[::-1]
    a, b = M.setdefault(k, ([], []))
    idx = len(a)
    a.extend(np.c_[p, np.tile(n, (len(p), 1)), uv])
    for i in range(2, len(p)):
        b.append([idx, idx + i - 1, idx + i])


def save(path, materials, offsets):
    verts = np.array([v[:3] for vs, _ in M.values() for v in vs])
    origin = np.round((verts.min(0) + verts.max(0)) / 2, 3)

    def head(ty, p):
        lo = p.min(0)
        hi = p.max(0)
        return st.pack(
            "<BBH10f", 4, ty, 0, *lo, *hi, *((lo + hi) / 2), np.linalg.norm(hi - lo) / 2
        )

    children = {}
    for k, (vs, ts) in M.items():
        a = np.array(vs)
        a[:, :3] -= origin
        n = a[:, 3:6]
        T = np.cross(n, np.eye(3)[np.argmin(abs(n), axis=1)])
        T /= np.linalg.norm(T, axis=1)[:, None]
        kind = offsets.get(k)
        if kind:
            a[:, 6:8] += kind
        v = np.c_[a[:, :6], T, np.cross(n, T), a[:, 6:], np.zeros(len(a))].astype("<f4")
        if not np.isfinite(v).all() or len(v) >= 65536:
            raise ValueError("Invalid or oversized OGF leaf")
        mat = materials[k].replace("/", chr(92))
        children[len(children)] = mk(
            {
                1: head(5, a[:, :3]),
                2: mat.encode() + b"\0models\\model\0",
                3: st.pack("II", 0x12071980, len(v)) + v.tobytes(),
                4: st.pack("I", len(ts) * 3) + np.array(ts, "<u2").tobytes(),
            }
        )
    p = verts - origin
    lo = p.min(0)
    hi = p.max(0)
    cen = (hi + lo) / 2
    box = st.pack("<15f", *np.eye(3).flatten(), *cen, *((hi - lo) / 2))
    data = mk(
        {
            1: head(10, p),
            9: mk(children),
            13: st.pack("I", 1) + b"link\0\0" + box,
            16: st.pack("I", 1)
            + b"objects\\tin_can\0"
            + st.pack("I", 1)
            + box
            + bytes(48)
            + st.pack("<29f", 0, *([0, 0, 1, 1] * 3), 1, 1, *([0] * 10), 1, *cen),
        }
    )
    with Path(path).open("xb") as f:
        f.write(data)
    print(
        path,
        len(data),
        sum(len(t) for v, t in M.values()),
        verts.min(0).round(3),
        verts.max(0).round(3),
    )
    M.clear()
    return origin


M = {}
X, Y, Z = np.eye(3)


def beam(k, a, b, w, h=None, bevel=0.003, side=None, sides=0):
    a = np.array(a)
    b = np.array(b)
    t = unit(b - a)
    e = unit(np.cross(t, side if side is not None else (Y if abs(t[1]) < 0.98 else X)))
    f = np.cross(t, e)
    w /= 2
    h = h / 2 if h else w
    g = min(w * 0.49, h * 0.49, bevel)
    xy = [
        (-w, -h + g),
        (-w + g, -h),
        (w - g, -h),
        (w, -h + g),
        (w, h - g),
        (w - g, h),
        (-w + g, h),
        (-w, h - g),
    ]
    if sides:
        xy = [
            (w * np.cos(q), h * np.sin(q)) for q in np.arange(sides) * math.tau / sides
        ]
    off = [e * x + f * y for x, y in xy]
    for i, o in enumerate(off):
        u = off[i - 1]
        face(k, [a + u, b + u, b + o, a + o], u + o)
    face(k, [a + o for o in off], -t)
    face(k, [b + o for o in off], t)


def block(k, c, dim, bev=0.004):
    i = np.argmax(dim)
    ax = np.eye(3)[i]
    half = ax * dim[i] / 2
    beam(k, c - half, c + half, *[dim[j] for j in [(2, 1), (2, 0), (0, 1)][i]], bev)
