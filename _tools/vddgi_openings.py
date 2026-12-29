"""Compare VDDGI to PT around the Cordon openings. See docs/VDDGI-portals.md."""
import argparse
from pathlib import Path

import numpy as np
from vddgi_reference import load, LUMA


BOXES = {
    "room": [(211, 15, 423, 157)],
    "hall": [(70, 22, 180, 200), (466, 20, 582, 204), (252, 59, 378, 245)],
    "entry": [(100, 38, 226, 215), (244, 30, 443, 320)],
}


def compare(path, scene, match=None):
    samples, valid, gather, reference, split = load(path)
    if samples != 1024 or valid.shape != (338, 636):
        raise ValueError(f"{path}: expected 636x338, 1024 spp")
    pixels = np.memmap(path, dtype="<f4", mode="r", offset=16, shape=(*valid.shape, 5, 4))
    depths = [pixels[:, :, 1, 3]]
    if match is not None:
        # Primary samples can land on different sides of the sill after
        # camera jitter. Compare the same surface, even at depth edges.
        count, mask, *_ = load(match)
        if count != samples or mask.shape != valid.shape:
            raise ValueError(f"{match}: incompatible capture")
        other = np.memmap(match, dtype="<f4", mode="r", offset=16, shape=pixels.shape)
        valid &= mask
        depths.append(other[:, :, 1, 3])
        valid &= np.linalg.norm(pixels[:, :, 0, :3] - other[:, :, 0, :3], axis=2) < 0.01
        valid &= (pixels[:, :, 1, :3] * other[:, :, 1, :3]).sum(axis=2) > 0.99
    # Use the same edge mask for both halves of a pair.
    edge = np.zeros_like(valid)
    for depth in depths:
        for axis in (0, 1):
            curve = np.roll(depth, 1, axis) + np.roll(depth, -1, axis) - 2 * depth
            edge |= np.abs(curve) > 0.02 * depth

    region = np.zeros_like(valid)
    for x, y, right, bottom in BOXES[scene]:
        region[y:bottom, x:right] = True
    region &= valid
    delta = (gather - reference) @ LUMA
    pt = reference @ LUMA
    noise = split @ LUMA
    rows = []
    for mask in (region, region & edge, region & ~edge, valid):
        total = pt[mask].sum()
        if total <= 0:
            raise ValueError(f"{path}: empty or unlit region")
        rows.append([100 * abs(delta[mask]).sum() / total,
                     100 * delta[mask].sum() / total,
                     100 * abs(noise[mask]).sum() / total])
    return np.array(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    parser.add_argument("--paired", action="store_true",
                        help="compare two folders on matching world positions and normals")
    args = parser.parse_args()
    if args.paired and len(args.folders) != 2:
        parser.error("--paired requires two folders")
    print("folder scene region absolute_pct signed_pct split_pct")
    for i, folder in enumerate(args.folders):
        for scene in BOXES:
            runs = []
            for suffix in ("", "2"):
                name = f"{scene}{suffix}.bin"
                match = args.folders[1 - i] / name if args.paired else None
                runs.append(compare(folder / name, scene, match))
            for label, row in zip(("openings", "edges", "interior", "frame"), np.mean(runs, axis=0)):
                print(folder.name, scene, label, *(f"{v:.2f}" for v in row))
