"""Check stationary daylight response in linear r_gi_reference captures."""
import argparse
from pathlib import Path
import json

import numpy as np
from vddgi_reference import LUMA, load


# Pixel bounds in the 2544 x 1353 entrance test, fixed j3n5 camera.
ROOM = {
    "left": (980, 695, 1140, 775),
    "right": (1390, 695, 1550, 775),
    "shadow": (880, 902, 1010, 1000),
    "floor": (1120, 1080, 1410, 1200),
    "middle": (1205, 425, 1310, 615),
    "corner": (853, 482, 917, 612),
    "upper": (1190, 32, 1330, 195),
}


def evaluate(folder):
    names = ("zero", "half", "full", "repeat", "exposure")
    data = [load(folder / (name + ".bin")) for name in names]
    n, valid = data[0][:2]
    if any(k != n or v.shape != valid.shape for k, v, *_ in data):
        raise ValueError("Capture sizes or sample counts differ")
    shared = np.logical_and.reduce([item[1] for item in data])
    h, w = shared.shape
    results = {}
    for name, box in ROOM.items():
        x, y, r, b = np.rint(np.array(box) * [w/2544, h/1353, w/2544, h/1353]).astype(int)
        area = np.s_[y:b, x:r]
        mask = shared[area]
        if not mask.any():
            raise ValueError(f"No common receiver pixels in {name}")
        # Compare means of the same screen footprint across the five captures.
        # Normalize by the full signal so a weak sun contribution cannot
        # inflate a residual through division by a near-zero difference.
        values = np.array([[np.mean(image[area][mask] @ LUMA) for image in item[2:]]
                           for item in data])
        zero, half, full, repeat, exposure = values
        high = (full + repeat) * 0.5
        if min(high[:2]) <= 0 or np.any(values[:, 1] <= 0):
            raise ValueError(f"Missing daylight in {name}")
        residual = (half - (zero + high) * 0.5)[:2] / high[:2]
        results[name] = dict(
            pixels=int(mask.sum()),
            means=dict(zip(names, values[:, :2].tolist())),
            pt_error_pct=(100 * (values[:, 0] / values[:, 1] - 1)).tolist(),
            midpoint_pct=(100 * residual).tolist(),
            repeat_pct=float(100 * (repeat[0] - full[0]) / high[0]),
            exposure_pct=float(100 * (exposure[0] - high[0]) / high[0]),
            pt_split_pct=(100 * np.abs(values[:, 2]) / values[:, 1]).tolist(),
        )
    return {"paths": n, "order": names, "regions": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.folder), indent=2, allow_nan=False))
