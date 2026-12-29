"""Compare GSQ1 door runs with independent r_profiler 2 windows."""
import argparse
import re
from pathlib import Path

import numpy as np

from vddgi_floor_motion import track, summarize
from vddgi_warmup import read_inputs


def gpu(path):
    log = path.read_text(encoding="utf-8", errors="replace")
    section = log.split("> r_profiler 2")[-1].split("> r_profiler 0")[0]
    if "> r_profiler 2" not in log or "r_gi_sequence" in section:
        raise ValueError(f"{path}: expected a separate profiler pass")
    # The first dump is partial. Subsequent VK Frame windows report
    # averages. VK Perf gives individual last-frame timestamps per zone.
    frames = re.findall(r"\[VK Frame\] n=(\d+).*?gpu avg=([\d.]+) p95=([\d.]+)", section)[1:]
    zones = [dict(re.findall(r"([\w/]+)=([\d.]+)\(", line))
             for line in section.splitlines() if "[VK Perf]" in line][1:]
    if len(frames) < 3 or len(frames) != len(zones):
        raise ValueError(f"{path}: incomplete profiler windows")
    return np.array(frames, float), np.array([[z[k] for k in
        ("Gather/Trace", "Gather/Resolve", "World/Gather", "WRC", "DDGI")] for z in zones], float)


def motion(folder, spot):
    t0, y0 = track(folder / "static.bin", spot=spot)
    if np.ptp(t0["eye"], axis=0).max() > .002:
        raise ValueError("expected a stationary control")
    records = [track(folder / (key + ".bin"), spot=spot) for key in ("move", "travel")]
    # The jamb blocks the right corner from outside. Never count hidden
    # points as black, or bridge gaps between captures in frame deltas.
    for t, _ in records:
        if (np.linalg.norm(np.diff(t["eye"], axis=0), axis=1) > .25).any():
            raise ValueError(f"{folder}: cut in continuous capture")
    z = np.concatenate([t["eye"][:, 2] for t, _ in records])
    if z.min() > -139.8 or z.max() < -138.6:
        raise ValueError(f"{folder}: route does not cross the doorway")
    keep = (z >= (-139.401 if spot else -140.41)) & (z <= -138.39)
    fields = np.concatenate([a for _, a in records])
    if keep.sum() < 60:
        raise ValueError("too few visible frames")
    return y0, fields, keep, z


def measure(series, common):
    y0, fields, keep, z = series
    fixed = y0[:, common, 2]
    y = fields[:, common, 2]
    mean = y.mean(1)
    pairs = keep[1:] & keep[:-1]
    pairs[len(y)//2-1] = False
    scale = mean[keep].mean()
    if scale <= 0 or fixed.mean() <= 0:
        raise ValueError("unlit track")
    if not pairs.any():
        raise ValueError("no consecutive visible frames")
    steps = abs(np.diff(mean)[pairs]) / scale
    i = int(np.flatnonzero(pairs)[np.argmax(steps)])
    weight = fields[i+1, common, 6].mean()
    return dict(points=int(common.sum()), frames=int(keep.sum()), mean=scale,
                stationary=fixed.std(0).mean()/fixed.mean(),
                moving=y[keep].std(0).mean()/scale,
                step95=np.percentile(steps, 95), maximum=steps.max(),
                worst_z=z[i+1], history=weight)


def compare(folders):
    reference = None
    for folder in folders:
        log = folder / "run.log"
        stamps = list(read_inputs(log).values())
        if not stamps:
            raise ValueError(f"{folder}: missing lighting stamps")
        if reference is None:
            reference = stamps[0]
        if any(s != reference for s in stamps):
            raise ValueError(f"{folder}: lighting changed")
        _, _, _, _, cuts = summarize(folder / "cut.bin")
        if not cuts:
            raise ValueError(f"{folder}: demo switch did not produce a camera cut")
        for frame, ratio, history in cuts:
            print(f"{folder} cut frame={frame} resolved/spatial={ratio:.3f} history={history:.3f}")
        windows, zones = gpu(log)
        n, avg, p95 = windows.T
        print(f"GPU n={n.sum():.0f} avg={np.average(avg, weights=n):.3f} ms "
              f"median window p95={np.median(p95):.2f} ms")
        print("Zone medians (Trace Resolve Gather WRC DDGI)", np.median(zones, axis=0))
    for spot in (True, False):
        runs = [motion(folder, spot) for folder in folders]
        common = np.logical_and.reduce([
            np.isfinite(y0[..., 2]).all(0) & np.isfinite(y[keep, :, 2]).all(0)
            for y0, y, keep, _ in runs])
        if not common.any():
            raise ValueError("no common tracks")
        for folder, run in zip(folders, runs):
            print(folder, "peak" if spot else "floor",
                  "points={points} frames={frames} Y={mean:.6f} static={stationary:.2%} "
                  "moving={moving:.2%} step95={step95:.2%} max={maximum:.2%} "
                  "at Z={worst_z:.3f} history={history:.3f}".format(
                      **measure(run, common)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    compare(parser.parse_args().folders)
