"""Whole-frame VDDGI vs PT for r_gi_reference captures. See docs/VDDGI-rt-preset.md.

For each capture: frame energy (VDDGI/PT - 1), 40x34 px tiles whose PT is lit
and whose half-sample split is under 10%, the median tile error, and the share
of tiles off by more than 20% and 35%. `static` repeats the energy without the
tiles off by more than 35% (movable props and doors, which Gather leaves to the
probe fallback) and reports the PT share it dropped. Captures whose PT is
almost black (sealed rooms with lamps off) report too few tiles.
"""
import sys, json
from pathlib import Path
import numpy as np
from vddgi_reference import load, LUMA, render

def tiles(valid, g, r, noise, tw=40, th=34):
    h, w = valid.shape; out = []
    for y in range(0, h - th + 1, th):
        for x in range(0, w - tw + 1, tw):
            m = valid[y:y+th, x:x+tw]
            if m.mean() < 0.5: continue
            gs, rs, ns = g[y:y+th, x:x+tw][m].mean(), r[y:y+th, x:x+tw][m].mean(), abs(noise[y:y+th, x:x+tw][m].mean())
            out.append((gs, rs, ns))
    return np.array(out)

def one(path):
    n, valid, g, r, half = load(path)
    gl, rl, hl = g @ LUMA, r @ LUMA, half @ LUMA
    t = tiles(valid, gl, rl, hl)
    lit = t[:, 1] > 0.02 * t[:, 1].max()
    reliable = lit & (t[:, 2] < 0.1 * t[:, 1])
    rel = t[reliable]
    if len(rel) < 20: return dict(energy=None, tiles=int(len(rel)), med_abs=None, over35=None)
    err = rel[:, 0] / rel[:, 1] - 1
    dark = rel[:, 1] < np.percentile(rel[:, 1], 33)
    return dict(energy=round(100 * (gl[valid].sum() / rl[valid].sum() - 1), 1),
                tiles=int(reliable.sum()), med_abs=round(100 * float(np.median(abs(err))), 1),
                over20=round(100 * float((abs(err) > 0.2).mean()), 1), over35=round(100 * float((abs(err) > 0.35).mean()), 1),
                dark=round(100 * float(np.median(err[dark])), 1) if dark.any() else None,
                bright=round(100 * float(np.median(err[~dark])), 1) if (~dark).any() else None)


def static_energy(path, cut=0.35):
    """Energy over tiles whose error stays under `cut`: drops movable props that Gather leaves to probes."""
    n, valid, g, r, half = load(path)
    gl, rl, hl = g @ LUMA, r @ LUMA, half @ LUMA
    h, w = valid.shape; G = R = 0.0; dropped = 0; total = 0
    for y in range(0, h - 33, 34):
        for x in range(0, w - 39, 40):
            m = valid[y:y+34, x:x+40]
            if not m.any(): continue
            gs, rs = gl[y:y+34, x:x+40][m].sum(), rl[y:y+34, x:x+40][m].sum(); total += rs
            if rs > 0 and abs(gs / rs - 1) > cut and abs(hl[y:y+34, x:x+40][m].sum()) < 0.1 * rs: dropped += rs; continue
            G += gs; R += rs
    return round(100 * (G / R - 1), 1), round(100 * dropped / total, 1)


if __name__ == '__main__':
    root = Path(sys.argv[1]); rows = {}
    for f in sorted(root.glob('*.bin')):
        row = one(f)
        if row['energy'] is not None:
            row['static'], row['dropped'] = static_energy(f)
        if len(sys.argv) > 2: render(f, root / f.stem)
        rows[f.stem] = {k: (None if v is None else float(v)) for k, v in row.items()}
        print(f'{f.stem:22s}', rows[f.stem])
    json.dump(rows, open(root / 'frame.json', 'w'), indent=1)
