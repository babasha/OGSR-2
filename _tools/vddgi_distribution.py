"""Spatial first-bounce distribution in paired Cordon GP04/GP05 captures or single GP06 solar captures."""
import argparse
from pathlib import Path

import numpy as np
from vddgi_detail import same_surface
from vddgi_patch import LUMA, read_patch
from vddgi_surface import pair, regions


def combine(runs):
    a, valid, ref, fields = pair(*runs[0])
    floor = a["patch"] @ LUMA
    resolved = fields[..., 1].astype(float)
    for on, off in runs[1:]:
        b, keep, other, tests = pair(on, off)
        if (a["white"] != b["white"] or
                any(not np.array_equal(a[k], b[k]) for k in ("lo", "hi"))):
            raise ValueError("different materials or source bounds")
        valid &= keep & same_surface(a, b)
        ref += other
        floor += b["patch"] @ LUMA
        resolved += tests[..., 1]
    if not valid.any():
        raise ValueError("captures have no common receivers")
    return a, valid, ref/len(runs), resolved/len(runs), floor/len(runs)


def solar_measurement(path):
    a = read_patch(path, receiver=True, solar=True)
    return a, a["valid"].copy(), a["sun"] @ LUMA, a["kernels"][..., 1], a["patch"] @ LUMA


def combine_solar(paths):
    runs = [solar_measurement(path) for path in paths]
    a, valid = runs[0][:2]
    if len({bool(np.any(run[2])) for run in runs}) != 1:
        raise ValueError("cannot average solar and zero-reference captures")
    for b, *_ in runs[1:]:
        if (a["valid"].shape != b["valid"].shape or
                any(not np.array_equal(a[k], b[k]) for k in ("lo", "hi"))):
            raise ValueError("different dimensions or source bounds")
        valid &= same_surface(a, b)
    if not valid.any():
        raise ValueError("captures have no common receivers")
    return (a, valid, *(np.mean([r[i] for r in runs], axis=0, dtype=float)
                        for i in (2, 3, 4)))


def distribution(a, valid, ref, resolved, floor):
    zones = dict(regions(a))
    zones["front"] = zones["wall -X"] | zones["wall +X"]
    for zone, region in zones.items():
        mask = valid & region
        if mask.sum() < 100:
            continue
        p = a["pos"][mask].astype(float)
        # Compare surface patches of equal area to reduce perspective bias.
        axes = [0, 2] if zone in ("ceiling", "floor") else [2, 1] if zone == "end wall" else [0, 1]
        grid = np.floor(p[:, axes]*5).astype(int)
        cells, index, count = np.unique(grid, axis=0, return_inverse=True, return_counts=True)
        use = count >= 24
        if use.sum() < 4:
            continue

        def means(v):
            return (np.bincount(index.ravel(), weights=v)/count)[use]

        x, y = means(p[:, axes[0]]), means(p[:, axes[1]])
        r, g = means(ref[mask]), means(resolved[mask])
        if min(r.sum(), g.sum()) <= 0:
            continue
        # Preserve signed sun-on minus sun-off differences, including noise.
        delta = g/g.sum() - r/r.sum()
        errors = abs(g-r)
        worst = np.argmax(errors)
        lower = cells[use][worst] / 5
        axis_names = "".join("XYZ"[i] for i in axes)
        yield dict(zone=zone, cells=len(r), ref=r.mean(), gather=g.mean(),
                   axes=axis_names, lo0=lower[0], lo1=lower[1],
                   worst_ref=r[worst], worst_gather=g[worst],
                   error_share=errors[worst]/errors.sum() if errors.sum() else 0.0,
                   ratio=g.sum()/r.sum(), floor_share=means(floor[mask]).sum()/r.sum(),
                   shift_cm=100*np.hypot(x @ delta, y @ delta),
                   relative_l1=errors.sum()/r.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--solar", nargs="+", type=Path, help="GP06 captures, no subtraction")
    source.add_argument("--pair", nargs=2, action="append", type=Path,
                        metavar=("SUN", "OFF"))
    parser.add_argument("--repeatability", action="store_true",
                        help="compare two runs on the same cells, relative to run one")
    args = parser.parse_args()
    if args.repeatability and len(args.pair or args.solar) != 2:
        parser.error("--repeatability requires two pairs or two solar captures")
    data = combine_solar(args.solar) if args.solar else combine(args.pair)
    if args.solar and not np.any(data[2]):
        a, valid, _, g, _ = data
        print("Zero RT reference | absolute Gather mean | maximum")
        for zone, region in regions(a):
            residual = abs(g[valid & region])
            if residual.size:
                print(f"{zone} | {residual.mean():.4e} | {residual.max():.4e}")
        raise SystemExit(0)
    print("zone | cells | RT | Gather | Gather/RT | floor box/RT | shift cm | L1")
    for row in distribution(*data):
        print("{zone} | {cells} | {ref:.6f} | {gather:.6f} | {ratio:.1%} | "
              "{floor_share:.1%} | {shift_cm:.2f} | {relative_l1:.1%}".format(**row))

    if args.solar:
        print("largest absolute error | cell lower corner | RT | Gather | share of L1 numerator")
        for row in distribution(*data):
            print("{zone} | {axes} ({lo0:.1f}, {lo1:.1f}) | {worst_ref:.7f} | "
                  "{worst_gather:.7f} | {error_share:.1%}".format(**row))

    if args.repeatability:
        a, valid, _, _, floor = data
        print("component | zone | run 1 | run 2 | L1")
        if args.solar:
            runs = [solar_measurement(path) for path in args.solar]
            components = [("RT", [r[2] for r in runs]), ("Gather sun", [r[3] for r in runs])]
        else:
            runs = [pair(*paths) for paths in args.pair]
            components = (
                ("RT", [r[2] for r in runs]),
                ("Gather on", [r[0]["kernels"][..., 1] for r in runs]),
                ("Gather off", [read_patch(off, receiver=True)["kernels"][..., 1]
                                for _, off in args.pair]),
                ("Gather difference", [r[3][..., 1] for r in runs]),
            )
        for label, values in components:
            for row in distribution(a, valid, *values, floor):
                print(label, "| {zone} | {ref:.7f} | {gather:.7f} | "
                      "{relative_l1:.1%}".format(**row))
