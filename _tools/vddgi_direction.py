"""Summarize GP03 axis responses. Requires numpy."""
from pathlib import Path
import struct
import sys

import numpy as np


def read(path):
    data = Path(path).read_bytes()
    magic, w, h, spp, *box = struct.unpack_from("<4I6f", data)
    if magic != 0x33305047 or w*h < 19440 or not spp or spp % 8:
        raise ValueError("expected GP03")
    a = np.frombuffer(data, "<f4", offset=40).reshape(405, 6, 8, 5, 4).astype(float)
    if not np.isfinite(a).all() or not (a[..., 3:, 3] == spp/2).all():
        raise ValueError("invalid or incomplete capture")
    pos = a[:, 0, 0, 0, :3]
    if not np.allclose(pos[[0, -1]].ravel(), box):
        raise ValueError("capture bounds changed")
    valid = (a[..., 1, 3] == 1).all(axis=(1, 2))
    field = a[..., 2, :].mean(axis=2)
    halves = a[..., 3:, :2].mean(axis=2) * (2/spp)
    return pos, valid, field, halves


def vector(e):
    return e[:, ::2] - e[:, 1::2]


def metrics(ref, test):
    a, b = vector(ref), vector(test)
    na, nb = (np.linalg.norm(v, axis=1) for v in (a, b))
    mask = (na > np.maximum(1e-5, 0.25*ref.mean(axis=1))) & (nb > 1e-8)
    if not mask.any():
        return f"no directions, peak {test.max():.6g}"
    cos = (a[mask]*b[mask]).sum(axis=1)/(na[mask]*nb[mask])
    angle = np.degrees(np.arccos(np.clip(cos, -1, 1)))
    return (f"{len(angle)}/{len(a)}  median {np.median(angle):.2f}  p90 {np.percentile(angle,90):.2f}"
            f"  energy {test.sum()/ref.sum():.3f}  relative L1 {abs(test-ref).sum()/ref.sum():.3f}"
            f"  contrast {(nb.sum()/test.sum())/(na.sum()/ref.sum()):.3f}")


def report(path):
    pos, valid, field, halves = read(path)
    print(path, "stable", valid.sum(), "of", len(pos))
    if valid.any():
        print("atlas", metrics(halves[valid, :, :, 0].mean(axis=2), field[valid, :, 0]))
    ref = halves[..., 1].mean(axis=2)
    print("RT split", metrics(halves[..., 0, 1], halves[..., 1, 1]))
    for i, label in enumerate(("fixed", "receiver", "no view"), 1):
        print(label, metrics(ref, field[..., i]))


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        report(filename)
