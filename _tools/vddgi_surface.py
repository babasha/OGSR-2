"""GP04/GP05 paired sun-on/off measurements at full-resolution receivers."""
import argparse
from pathlib import Path

import numpy as np
from vddgi_patch import LUMA, read_patch


def pair(on, off):
    a, b = (read_patch(path, receiver=True) for path in (on, off))
    if a["white"] != b["white"]:
        raise ValueError("sun and control must use the same material mode")
    if (a["valid"].shape != b["valid"].shape or
            any(not np.array_equal(a[k], b[k]) for k in ("lo", "hi")) or
            np.any(b["sun"]) or np.any(b["direct"])):
        raise ValueError("expected matching bounds, dimensions and a sun-off control")
    match = a["valid"] & b["valid"]
    match &= np.linalg.norm(a["pos"] - b["pos"], axis=2) <= .02
    match &= (a["normal"] * b["normal"]).sum(axis=2) >= .99
    if not match.any():
        raise ValueError("no matching surfaces")
    return a, match, a["sun"] @ LUMA, a["kernels"] - b["kernels"]


def regions(a):
    x, y, z = a["pos"].transpose(2, 0, 1)
    nx, ny, nz = a["normal"].transpose(2, 0, 1)
    inside = ((x > -172.12) & (x < -168.1) & (y > -20.1) & (y < -16.9)
              & (z > -138.95) & (z < -135.95))
    wall = inside & (nz < -.9) & (abs(z+136.03) < .08)
    yield "wall -X", wall & (x < -170.1)
    yield "wall +X", wall & (x >= -170.1)
    yield "ceiling", inside & (ny < -.9) & (y > -17.65)
    yield "floor", inside & (ny > .9) & (y < -19.9)
    yield "end wall", inside & (nx < -.9) & (x > -168.32)


def measure(a, match, ref, fields):
    for label, region in regions(a):
        mask = region & match
        if mask.sum() < 100 or ref[mask].sum() <= 0:
            continue
        base, test = ref[mask], fields[mask]
        errors = abs(test - base[:, None]).sum(axis=0) / base.sum()
        yield label, int(mask.sum()), base.mean(), test.mean(axis=0), errors


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("on", type=Path)
    parser.add_argument("off", type=Path)
    args = parser.parse_args()
    print("Cordon entrance | count | RT | bilinear, depth16, depth64 | relative L1")
    for row in measure(*pair(args.on, args.off)):
        print(*row)
