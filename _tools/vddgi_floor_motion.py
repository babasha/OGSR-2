"""Follow fixed Cordon floor points across a GSQ1 camera transition."""
import argparse
from pathlib import Path

import numpy as np
from vddgi_sequence import load


def write_route(directory):
    # X-Ray row-vector view matrices. Refuse to replace existing recordings.
    t = np.radians(26)
    c, s = np.cos(t), np.sin(t)
    for name, positions in (("gi09sill", [-139.4]*10),
                            ("gi09through", [-140.4, -139.4, -138.4, -139.4]*20)):
        views = [np.linalg.inv([[1, 0, 0, 0], [0, c, s, 0], [0, -s, c, 0],
                                [-170.11, -18.60, z, 1]]) for z in positions]
        with (directory / (name + ".xrdemo")).open("xb") as stream:
            np.asarray(views, dtype="<f4").tofile(stream)


def axis(q, extent, n):
    # Gather sequence writes the last texel of each bin.
    grid = (np.ceil(np.arange(1, n+1)*extent/n) - .5)*2/extent - 1
    j = np.clip(np.searchsorted(grid, q), 1, n-1)
    return j-1, (q-grid[j-1]) / (grid[j]-grid[j-1])


def track(path, *, spot=False):
    t, samples, (gx, gy), mode, scale = load(path)
    if mode != 1 or scale != 2 or (gx, gy) != (636, 338):
        raise ValueError("expected 636x338 quarter-resolution GSQ1 mode 1")
    # Calibrated from inverse view depth along the central floor rows.
    height, tan_y = 1.413, .6677
    c, d = np.cos(np.radians(26)), np.sin(np.radians(26))
    good = ((abs(t["eye"][:, 0]+170.11) < .01) & (abs(t["eye"][:, 1]+18.60) < .01)
            & (np.linalg.norm(t["dir"]-[0, -d, c], axis=1) < .001))
    if spot:
        # Only the exposed strip of the GP06 peak cell lies on the floor.
        # Samples share GSQ1 taps and are not independent measurements.
        x, z = np.meshgrid(np.linspace(-168.20, -168.12, 9), np.linspace(-137.40, -137.20, 11))
    else:
        x, z = np.meshgrid(np.linspace(-170.8, -169.4, 24), np.linspace(-137.14, -136.42, 14))
    dz = z.ravel()-t["eye"][:, 2, None]
    depth = c*dz+d*height
    safe = np.maximum(depth, .01)
    i, u = axis((x.ravel()+170.11)/(safe*tan_y*gx/gy), gx, 128)
    j, v = axis((height*c-dz*d)/(safe*tan_y), gy, 72)
    valid = good[:, None] & (depth > 0) & (u >= 0) & (v >= 0) & (u <= 1) & (v <= 1)
    field = np.zeros((*u.shape, 8))
    for dy in range(2):
        for dx in range(2):
            tap = samples[np.arange(len(t))[:, None], j+dy, i+dx]
            weight = (v if dy else 1-v)*(u if dx else 1-u)
            field += tap*weight[..., None]
            valid &= abs(tap[..., 3]/safe-1) < .07
    field[~valid] = np.nan
    return t, field


def summarize(path):
    t, a = track(path)
    keep = np.isfinite(a[..., 2]).mean(axis=1) > .85
    if keep.sum() < 32:
        raise ValueError("not enough visible floor frames")
    jumps = np.r_[False, np.linalg.norm(np.diff(t["eye"], axis=0), axis=1) > 10]
    cuts = np.flatnonzero(keep & jumps)
    result = []
    for frame in cuts:
        spatial, resolved, weight = np.nanmean(a[frame][:, [1, 2, 6]], axis=0)
        result.append((int(frame), resolved/max(spatial, 1e-8), weight))
    # Exclude partial tracks for the temporal statistic.
    y = a[keep, :, 2]
    y = y[:, np.isfinite(y).all(axis=0)]
    if not y.size or y.mean() <= 0:
        raise ValueError("no complete illuminated tracks")
    return int(keep.sum()), y.shape[1], y.mean(), y.std(0).mean()/y.mean(), result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-route", type=Path)
    parser.add_argument("captures", nargs="*", type=Path)
    args = parser.parse_args()
    if args.write_route:
        write_route(args.write_route)
    for path in args.captures:
        frames, points, mean, variation, cuts = summarize(path)
        print(f"{path} frames={frames} points={points} Y={mean:.6f} variation={variation:.2%}")
        for index, ratio, weight in cuts:
            print(f"  cut {index} resolved/spatial={ratio:.3f} history={weight:.3f}")
