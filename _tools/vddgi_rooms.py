"""Find interior viewpoints on a level and write camera demos for them. See docs/VDDGI-rt-preset.md.

Reads levels/<level>/level.cform from gamedata.sq_levels, keeps points under a
flat ceiling with walls close on most sides, and prints them as JSON. With
--demos it writes one .xrdemo per pick (spread at least --spread m apart) for
`demo_play <name>,160`.
"""
import argparse, sys, struct, json
from pathlib import Path
import numpy as np


def extract(game, level):
    from PySquashfsImage import SquashFsImage
    from PySquashfsImage.compressor import LZ4Compressor
    import lz4.block
    # SquashFS stores raw blocks, not LZ4 frames (PySquashfsImage 0.9.0).
    LZ4Compressor.uncompress = lambda self, src, size, outsize: lz4.block.decompress(src, uncompressed_size=outsize)
    archive = SquashFsImage.from_file(str(Path(game) / 'gamedata.sq_levels'))
    return archive.root.select(f'levels/{level}/level.cform').read_bytes()


def camera(a, b, frames=100):
    a, b = np.asarray(a, float), np.asarray(b, float)
    unit = lambda x: x / np.linalg.norm(x)
    z = unit(b - a); x = unit(np.cross([0, 1, 0], z)); m = np.eye(4)
    m[:3, :3] = [x, np.cross(z, x), z]; m[3, :3] = a
    return np.linalg.inv(m).astype('<f4').tobytes() * frames

def load(b):
    ver, nv, nf = struct.unpack_from('<3I', b, 0)
    v = np.frombuffer(b, '<f4', nv * 3, 36).reshape(-1, 3).astype(np.float64)
    f = np.frombuffer(b, '<u4', nf * 4, 36 + nv * 12).reshape(-1, 4)[:, :3]
    return v, f

class Grid:
    def __init__(self, v, f, cell=4.0):
        self.v0 = v[f[:, 0]]; self.e1 = v[f[:, 1]] - self.v0; self.e2 = v[f[:, 2]] - self.v0
        lo = np.minimum(np.minimum(v[f[:, 0]], v[f[:, 1]]), v[f[:, 2]]); hi = np.maximum(np.maximum(v[f[:, 0]], v[f[:, 1]]), v[f[:, 2]])
        self.cell = cell; self.org = lo.min(0)
        i0 = np.floor((lo[:, [0, 2]] - self.org[[0, 2]]) / cell).astype(int); i1 = np.floor((hi[:, [0, 2]] - self.org[[0, 2]]) / cell).astype(int)
        self.buckets = {}
        for t in np.nonzero(((i1 - i0) <= 4).all(1))[0]:
            for x in range(i0[t, 0], i1[t, 0] + 1):
                for z in range(i0[t, 1], i1[t, 1] + 1):
                    self.buckets.setdefault((x, z), []).append(t)
        self.buckets = {k: np.array(t) for k, t in self.buckets.items()}
    def tris(self, p0, p1):
        a = np.floor((np.minimum(p0, p1)[[0, 2]] - self.org[[0, 2]]) / self.cell).astype(int)
        b = np.floor((np.maximum(p0, p1)[[0, 2]] - self.org[[0, 2]]) / self.cell).astype(int)
        s = [self.buckets[(x, z)] for x in range(a[0], b[0] + 1) for z in range(a[1], b[1] + 1) if (x, z) in self.buckets]
        return np.unique(np.concatenate(s)) if s else np.zeros(0, int)
    def cast(self, o, d, tmax):
        t = self.tris(o, o + d * tmax)
        if not len(t): return np.inf
        e1, e2, v0 = self.e1[t], self.e2[t], self.v0[t]
        p = np.cross(d, e2); det = (e1 * p).sum(1); ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0); s = o - v0
        u = (s * p).sum(1) * inv; q = np.cross(s, e1); w = (d * q).sum(1) * inv; tt = (e2 * q).sum(1) * inv
        hit = ok & (u >= 0) & (w >= 0) & (u + w <= 1) & (tt > 1e-3) & (tt < tmax)
        return tt[hit].min() if hit.any() else np.inf

def find(v, f, lo, hi):
    c = v[f].mean(1); keep = ((c[:, [0, 2]] >= lo) & (c[:, [0, 2]] <= hi)).all(1); f = f[keep]
    g = Grid(v, f)
    n = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]]); area = np.linalg.norm(n, axis=1) / 2; n /= np.maximum(2 * area, 1e-9)[:, None]
    ceil = np.nonzero((n[:, 1] < -0.8) & (area > 0.05))[0]
    pts = []
    seen = set()
    for t in ceil:
        cc = v[f[t]].mean(0)
        key = tuple(np.floor(cc / 1.0).astype(int)[[0, 2]])
        if key in seen: continue
        seen.add(key)
        down = g.cast(cc - np.array([0, 0.05, 0]), np.array([0., -1, 0]), 6.0)
        if not (2.2 <= down <= 5.5): continue
        eye = cc - np.array([0, down, 0]) + np.array([0, 1.6, 0])
        ang = np.linspace(0, 2 * np.pi, 16, endpoint=False)
        dist = np.array([g.cast(eye, np.array([np.cos(a), 0, np.sin(a)]), 10.0) for a in ang])
        if (dist < 0.6).any(): continue
        walled = np.isfinite(dist).mean()
        up = g.cast(eye, np.array([0., 1, 0]), 6.0)
        if not np.isfinite(up): continue
        # a flat ceiling over a 1.5 m disc (not a branch or an eave), walls close on most sides
        offs = [np.array([dx, 0, dz]) for dx, dz in ((0.75, 0), (-0.75, 0), (0, 0.75), (0, -0.75))]
        ups = [g.cast(eye + o, np.array([0., 1, 0]), 6.0) for o in offs]
        if not all(np.isfinite(u) and abs(u - up) < 0.4 for u in ups): continue
        if not ((dist < 7.0).mean() >= 0.7 and 0.55 <= walled <= 0.94): continue
        best = ang[np.argmax(np.where(np.isfinite(dist), dist, 0))]
        depth = float(np.nanmax(np.where(np.isfinite(dist), dist, np.nan)))
        pts.append(dict(eye=eye.round(2).tolist(), walled=round(float(walled), 2), height=round(float(up + 1.6), 2),
                        look=[round(float(np.cos(best)), 3), -0.3, round(float(np.sin(best)), 3)], depth=round(depth, 1)))
    return sorted(pts, key=lambda p: -p['depth'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('game', help='game folder holding gamedata.sq_levels')
    ap.add_argument('level', help='e.g. l05_bar')
    ap.add_argument('--demos', help='savedgames folder to write <prefix>NN.xrdemo into')
    ap.add_argument('--prefix', default='rv')
    ap.add_argument('--count', type=int, default=12)
    ap.add_argument('--spread', type=float, default=12.0)
    a = ap.parse_args()
    b = extract(a.game, a.level)
    v, f = load(b)
    lo, hi = struct.unpack_from('<6f', b, 12)[0::2][:2], struct.unpack_from('<6f', b, 12)[3::2][:2]
    pts = [p for p in find(v, f, np.array(lo), np.array(hi)) if 2.3 <= p['height'] <= 6 and p['depth'] >= 3]
    pick = []
    for p in pts:
        if all(np.linalg.norm(np.array(p['eye'])[[0, 2]] - np.array(q['eye'])[[0, 2]]) > a.spread for q in pick): pick.append(p)
    pick = pick[:a.count]
    for i, p in enumerate(pick):
        p['name'] = f'{a.prefix}{i:02d}'
        if a.demos:
            Path(a.demos, p['name'] + '.xrdemo').write_bytes(camera(p['eye'], np.array(p['eye']) + np.array(p['look'])))
    json.dump(pick, sys.stdout, indent=1)


if __name__ == '__main__':
    main()
