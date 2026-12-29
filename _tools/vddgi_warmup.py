"""Inspect paired GSQ1 warm-up captures on the gi09sill camera."""
import argparse
from pathlib import Path
import re

import numpy as np
from vddgi_floor_motion import track


def read_inputs(log):
    records = {}
    for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
        if "[VK GI Input] " in line:
            fields = dict(re.findall(r"(\w+)=([^ ]+)", line.split("[VK GI Input] ")[1]))
            records[int(fields.pop("frame"))] = fields
    return records


def series(path):
    t, samples = track(path)
    valid = np.isfinite(samples[..., 2]).mean(1) > .95
    if valid.sum() < 128 or np.ptp(t["eye"][valid], axis=0).max() > .002:
        raise ValueError(f"{path}: expected fixed gi09sill camera")
    start = np.flatnonzero(valid)[0]
    if not valid[start:].all():
        raise ValueError(f"{path}: incomplete floor track")
    common = np.isfinite(samples[start:, :, 2]).all(0)
    return t[start:], samples[start:, common, :3].mean(1)


def settling(t, values, target):
    # Non-overlapping groups; demand at least two complete stable groups.
    n = len(values)//8
    blocks = values[:8*n].reshape(n, 8).mean(1)
    if not np.isfinite(target) or target <= 0:
        raise ValueError("need a positive target")
    last_bad = np.flatnonzero(abs(blocks/target-1) > .03)
    first = last_bad[-1]+1 if len(last_bad) else 0
    return None if first+2 > n else float(t["time"][8*first]-t["time"][0])


def measure(directory):
    inputs = read_inputs(directory / "run.log")
    captures = {key: series(directory / (key + ".bin"))
                for key in ("entry", "steady", "cold", "warm")}
    late_inputs = []
    for key, (t, channels) in captures.items():
        stamps = [inputs[int(f)] for f in t["frame"] if int(f) in inputs]
        if not stamps:
            raise ValueError(f"{directory}/{key}: no matching renderer input stamps")
        if key in ("steady", "warm"):
            late_inputs.extend(stamps)
    if any(row != late_inputs[0] for row in late_inputs):
        raise ValueError(f"{directory}: lighting inputs changed during settled measurements")
    log = (directory / "run.log").read_text(encoding="utf-8", errors="replace")
    counts = re.findall(r"render-geometry tables: (\d+) world groups .*?, (\d+) materials", log)
    if not counts:
        raise ValueError(f"{directory}: missing RT material table")
    groups, materials = map(int, counts[-1])
    return captures, late_inputs[0], groups, materials


def report(folders):
    reference = None
    for folder in folders:
        captures, inputs, groups, materials = measure(folder)
        if reference is None:
            reference = inputs
            print("Lighting", reference)
        if inputs != reference:
            raise ValueError(f"{folder}: different lighting inputs {inputs}")
        print(folder, "world groups", groups, "materials", materials)
        for start, end in (("entry", "steady"), ("cold", "warm")):
            t, channels = captures[start]
            raw, spatial, resolved = captures[end][1].mean(0)
            seconds = settling(t, channels[:, 2], resolved)
            print(f"  {start} -> {end}: Y {raw:.6f} {spatial:.6f} {resolved:.6f}, "
                  f"3% band (s): {seconds if seconds is not None else 'not reached'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    report(parser.parse_args().runs)
