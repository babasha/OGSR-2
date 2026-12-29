"""Measure rate changes on the half-resolution receiver grid (Cordon cameras)."""
import argparse
from pathlib import Path

import numpy as np

from vddgi_openings import BOXES
from vddgi_reference import load, LUMA


def capture(path):
    spp, valid, gi, pt, noise = load(path)
    g = np.memmap(path, dtype="<f4", mode="r", offset=16, shape=(*valid.shape, 5, 4))
    return spp, valid, gi @ LUMA, pt @ LUMA, noise @ LUMA, g


def reconstruct(source, depth):
    """Scalar ddgi_receiver.glsl gatherUpsample at half-resolution texel centres."""
    h, w = source.shape[:2]
    y, x = np.indices(depth.shape, dtype=np.float32)
    x = (x + .5) * (w / depth.shape[1]) - .5
    y = (y + .5) * (h / depth.shape[0]) - .5
    left, top = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = x - left, y - top
    total, weighted, plain = np.zeros((3, *depth.shape))
    for j in (0, 1):
        for i in (0, 1):
            tap = source[np.clip(top + j, 0, h-1), np.clip(left + i, 0, w-1), 2]
            bw = (fx if i else 1-fx) * (fy if j else 1-fy)
            lum = tap[:, :, :3] @ LUMA
            weight = bw * np.exp(-16 * abs(tap[:, :, 3]-depth) / np.maximum(depth, .1))
            total += weight
            weighted += weight * lum
            plain += bw * lum
    return np.where(total > 1e-4, weighted / np.maximum(total, 1e-4), plain)


def measure(quarter, adaptive, half, scene):
    q, a, h = (capture(folder / (scene + ".bin")) for folder in (quarter, adaptive, half))
    if not (q[0] == a[0] == h[0] and q[1].shape == (338, 636)
            and a[1].shape == h[1].shape == (676, 1272)):
        raise ValueError("Expected equal spp at 636x338, 1272x676, 1272x676")
    # Each fine capture supplies its own PT and depth. Restrict the two
    # fine grids to matching geometry. Quarter uses the adaptive grid.
    valid = a[1] & h[1]
    pos, other = a[5], h[5]
    valid &= np.linalg.norm(pos[:, :, 0, :3] - other[:, :, 0, :3], axis=2) < .01
    valid &= (pos[:, :, 1, :3] * other[:, :, 1, :3]).sum(axis=2) > .99
    region = np.zeros_like(valid)
    for x, y, right, bottom in BOXES[scene]:
        region[2*y:2*bottom, 2*x:2*right] = True
    region &= valid
    depth = pos[:, :, 1, 3]
    edge = np.zeros_like(valid)
    for axis in (0, 1):
        edge |= abs(np.roll(depth, 1, axis)+np.roll(depth, -1, axis)-2*depth) > .02*depth
    low = reconstruct(q[5], depth)
    for name, mask in (("openings", region), ("edges", region & edge), ("frame", valid)):
        row = []
        for estimate, ref in ((low, a), (a[2], a), (h[2], h)):
            energy = ref[3][mask].sum()
            if energy <= 0 or not np.isfinite(estimate[mask]).all():
                raise ValueError(f"Invalid region {scene} {name}")
            row.append(100 * abs(estimate[mask]-ref[3][mask]).sum() / energy)
        yield name, int(mask.sum()), row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("quarter", "adaptive", "half"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print("scene region count quarter_reconstructed_pct adaptive_pct half_pct")
    for scene in BOXES:
        for name, count, values in measure(args.quarter, args.adaptive, args.half, scene):
            print(scene, name, count, *(f"{x:.2f}" for x in values))
