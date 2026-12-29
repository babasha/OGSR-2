"""Compare GP04/GP05 runs against the same pair of independently seeded sun references."""
import argparse
from pathlib import Path

import numpy as np
from vddgi_patch import LUMA, read_patch
from vddgi_surface import pair, regions


def same_surface(a, b):
    return (a["valid"] & b["valid"]
            & (np.linalg.norm(a["pos"] - b["pos"], axis=2) <= .02)
            & ((a["normal"] * b["normal"]).sum(axis=2) >= .99))


def relative_l1(reference, value, mask, block=1):
    def reduce(field):
        grid = np.where(mask, field, 0.)
        if block == 1:
            return grid
        h, w = grid.shape
        rows = np.add.reduceat(grid, np.arange(0, h, block), axis=0)
        return np.add.reduceat(rows, np.arange(0, w, block), axis=1)

    a, b = reduce(reference), reduce(value)
    return abs(a-b).sum() / a.sum()


def compare(first, second, pairs):
    a, b = (read_patch(file, receiver=True) for file in (first, second))
    if a["white"] != b["white"]:
        raise ValueError("different reference materials")
    valid = same_surface(a, b)
    x, y = (data["sun"] @ LUMA for data in (a, b))
    ref = (x+y)*.5
    fields = {}
    for label, on, off in pairs:
        c, keep, _, result = pair(on, off)
        if c["white"] != a["white"]:
            raise ValueError("different receiver and reference materials")
        valid &= keep & same_surface(a, c)
        fields[label] = result[..., 1]
    if not valid.any() or not np.any(x[valid] != y[valid]):
        raise ValueError("need overlapping surfaces and independently seeded references")
    for zone, region in regions(a):
        mask = region & valid
        if mask.sum() < 100 or min(x[mask].sum(), y[mask].sum()) <= 0:
            continue
        for label, field in fields.items():
            yield (zone, label, int(mask.sum()), relative_l1(x, y, mask),
                   relative_l1(ref, field, mask), relative_l1(ref, field, mask, 16),
                   field[mask].sum() / ref[mask].sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path)
    parser.add_argument("second", type=Path)
    parser.add_argument("--pair", nargs=2, action="append", required=True, type=Path,
                        metavar=("SUN", "OFF"))
    args = parser.parse_args()
    print("region | run | points | RT split | pixel L1 | block L1 | energy")
    cases = [(str(on), on, off) for on, off in args.pair]
    for zone, label, count, *values in compare(args.first, args.second, cases):
        print(zone, label, count, *(f"{v:.2%}" for v in values), sep=" | ")
