"""Compare GP06 variants on the same receivers and a fixed floor cell."""
import argparse
from pathlib import Path

import numpy as np
from vddgi_detail import same_surface
from vddgi_distribution import distribution, solar_measurement
from vddgi_surface import regions


def compare(groups, cell):
    corner = np.asarray(cell, dtype=float) * 5
    if not np.isfinite(corner).all() or not np.allclose(corner, np.rint(corner), rtol=0, atol=1e-6):
        raise ValueError("cell lower corner must be aligned to the 20 cm grid")
    runs = []
    for name, paths in groups:
        for path in paths:
            a, valid, ref, gather, floor = solar_measurement(path)
            if not np.any(ref):
                raise ValueError(f"{path}: zero solar reference")
            if not runs:
                anchor, common = a, valid.copy()
            if (common.shape != valid.shape or
                    any(not np.array_equal(anchor[k], a[k]) for k in ("lo", "hi"))):
                raise ValueError(f"{path}: incompatible bounds or dimensions")
            common &= same_surface(anchor, a)
            runs.append((name, ref, gather, floor))
    if not runs:
        raise ValueError("no measurements")

    pos = anchor["pos"][..., [0, 2]].astype(float)
    selected = common & dict(regions(anchor))["floor"]
    selected &= (np.floor(pos * 5) == np.rint(corner)).all(axis=-1)
    if selected.sum() < 24:
        raise ValueError("not enough common receivers at the requested floor cell")
    # Share a single RT estimate across variants. Repeated captures with
    # unchanged random seeds are not independent reference paths.
    ref = np.mean([row[1] for row in runs], axis=0)
    floor = np.mean([row[3] for row in runs], axis=0)
    peak = ref[selected].mean()
    if peak <= 0:
        raise ValueError("no reflected sunlight in selected cell")
    for name, _ in groups:
        fields = [row[2] for row in runs if row[0] == name]
        values = [g[selected].mean() / peak for g in fields]
        zones = {row["zone"]: row for row in distribution(
            anchor, common, ref, np.mean(fields, axis=0), floor)}
        if "floor" not in zones:
            raise ValueError(f"{name}: no measurable floor signal")
        yield name, zones, values, int(selected.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", nargs="+", action="append", required=True,
                        help="label followed by one or more GP06 captures")
    parser.add_argument("--cell", type=float, nargs=2, default=(-168.2, -137.4),
                        metavar=("X", "Z"), help="lower corner of a 20 cm floor cell")
    args = parser.parse_args()
    if any(len(group) < 2 for group in args.group):
        parser.error("provide at least one capture per label")
    groups = [(label, list(map(Path, paths))) for label, *paths in args.group]
    if len(set(name for name, _ in groups)) != len(groups):
        parser.error("group labels must be unique")
    print("group | samples | cell/RT | range | floor/RT | floor L1 | shift cm | wall L1")
    for name, zones, values, count in compare(groups, args.cell):
        wall = zones.get("front", {}).get("relative_l1", float("nan"))
        row = zones["floor"]
        print(f"{name} | {count} | {np.mean(values):.1%} | {min(values):.1%}-{max(values):.1%}"
              f" | {row['ratio']:.1%} | {row['relative_l1']:.1%} | {row['shift_cm']:.2f} | {wall:.1%}")
