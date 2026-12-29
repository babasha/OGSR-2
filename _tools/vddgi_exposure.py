"""Compare r_expo_debug 2 samples on the Cordon j3n2 doorway route."""
import argparse
from pathlib import Path
import re

import numpy as np


def read_log(path):
    samples = []
    with path.open("rb") as log:
        for line in log:
            match = re.search(rb"\[VK ExpoFrame\] (.*)", line)
            if match:
                samples.append([float(v) for v in match.group(1).split()])
    a = np.asarray(samples)
    if (a.ndim != 2 or a.shape[1] != 8 or not np.isfinite(a).all()
            or np.any(a[:, 1] <= 0) or np.any(a[:, 5:7] <= 0)):
        raise ValueError("Missing or invalid exposure data")
    return a


def crossings(samples):
    frame, dt, x, y, z, target, exposure, rate = samples.T
    # Exclude camera cuts, rate switches, skipped frames and stationary shots.
    track = ((abs(x + 170.11) < .01) & (abs(y + 18.6) < .01)
             & (z >= -141.7) & (z <= -137.6))
    valid = (track[:-1] & track[1:] & (np.diff(frame) == 1) & (np.diff(rate) == 0)
             & (abs(np.diff(z)) <= .3))
    steps = np.diff(np.log2(exposure))
    for limit in np.unique(rate):
        for name, sign in (("entry", 1), ("exit", -1)):
            mask = valid & (rate[1:] == limit) & (sign * np.diff(z) > 0)
            if not mask.any():
                raise ValueError(f"No {name} samples for rate {limit}")
            yield limit, name, int(mask.sum()), float(np.max(abs(steps[mask]) / dt[1:][mask])), float(
                100 * np.max(abs(np.exp2(steps[mask]) - 1)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--csv", type=Path)
    args = parser.parse_args()
    samples = read_log(args.log)
    if args.csv:
        np.savetxt(args.csv, samples, delimiter=",", fmt="%.6f",
                   header="frame,dt,x,y,z,target,exposure,limit")
    for rate, name, n, speed, delta in crossings(samples):
        print(f"{rate:g} {name}: {n} frames, peak {speed:.3f} EV/s, {delta:.2f}% per frame")
