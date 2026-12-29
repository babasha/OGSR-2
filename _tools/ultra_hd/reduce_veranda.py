"""Reduce the veranda fixture from fb2fe01. Always read original OGF files."""

import argparse
import itertools
import struct as st
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from mesh import chunks, geo, mk


def polys(p, t):
    ends = np.r_[np.flatnonzero(t[1:, 0] != t[:-1, 0]) + 1, len(t)]
    out = []
    for row in np.split(t, ends[:-1]):
        a = np.r_[row[0, :2], row[:, 2]]
        out.append(p[a])
    return out


def runner(f):
    # Keep high-curvature crests and decimate the flat areas in parametric space.
    grid = np.full((105, 79, 15), np.nan, dtype="f")
    sides = []
    for a in f[: 104 * 78 + 364]:
        uv = a[:, 12:14] - [-112, 160]
        ix = np.rint(uv * [104, 78]).astype(int)
        if np.max(abs(uv * [104, 78] - ix)) < 0.002 and np.ptp(ix, 0).tolist() == [
            1,
            1,
        ]:
            grid[ix[:, 0], ix[:, 1]] = a
        else:
            sides.append(a)
    assert len(sides) == 364 and np.isfinite(grid).all()
    xs = np.unique(np.r_[np.arange(0, 104, 3), np.arange(56, 82, 2), 104])
    ys = np.r_[np.arange(0, 69, 3), 69:79]
    xs = np.unique(np.r_[xs, 58:71])
    for i, x in enumerate(xs[:-1]):
        for j, y in enumerate(ys[:-1]):
            u, v = xs[i + 1], ys[j + 1]
            yield grid[[x, u, u, x], [y, y, v, v]]
    # Side walls follow exactly the same boundary samples.
    for edge in (grid[xs, 0], grid[-1, ys], grid[xs, -1][::-1], grid[0, ys][::-1]):
        for a, b in itertools.pairwise(edge):
            q = np.array([a, b, b, a])
            q[2:, 1] -= 0.004
            q[:, 12:14] = [
                [-111.82, 160.5],
                [-111.8, 160.5],
                [-111.8, 160.51],
                [-111.82, 160.51],
            ]
            yield oriented(q, (a[:3] - grid[52, 39, :3]) * [1, 0, 1])
    # One tapered ribbon for each pair of twisted threads.
    tail = f[104 * 78 + 364 :]
    # The long fringe strands occur in groups of twelve quads per tuft.
    k = 0
    while k < len(tail):
        if min(abs(tail[k][0, 13] - 160.81), abs(tail[k][0, 13] - 160.08)) < 0.001:
            a = tail[k]
            b = tail[k + 4]
            q = np.stack([a[0], b[1], b[1], a[0]])
            q[:, 2] += [-0.002, -0.001, 0.001, 0.002]
            q[:, 13] += [0, 0, 0.005, 0.005]
            yield oriented(q, [0, 1, 0])
            k += 12
        else:
            if abs(tail[k][0, 13] - 160.178) < 0.001:
                a = tail[k]
                b = tail[k + 2]
                q = np.stack([a[0], b[1], b[1], a[0]])
                q[:, 2] += [-0.0013, -0.0013, 0.0013, 0.0013]
                q[:, 13] += [0, 0, 0.004, 0.004]
                yield oriented(q, [0, 1, 0])
            k += 4


def oriented(q, n):
    v = np.cross(q[1, :3] - q[0, :3], q[2, :3] - q[0, :3])
    if v @ n < 0:
        q = q[::-1]
        v = -v
    q[:, 3:6] = v / max(np.linalg.norm(v), 1e-10)
    return q


def boards(f, floor):
    if not floor:
        yield from f[:108]
        f = f[108:]
    for j in range(18 if floor else 52):
        n = 175 if floor else 66
        strip = f[n * j : n * j + n]
        if floor:
            yield from strip[162:]
        arr = np.asarray(strip[: 162 if floor else 66]).reshape(-1, 6, 4, 15)
        # Quads run along the board. Canonicalize mirrored wall panels.
        axis = 2 if floor else 1
        rev = np.linalg.norm(arr[0, 0, 0, :3] - arr[0, 1, 3, :3]) > 0.00001
        if rev:
            arr = arr[:, :, ::-1]
        rows = np.concatenate((arr[:, :, [3, 0]], arr[-1:, :, [2, 1]]), axis=0)
        assert np.max(abs(rows[:, :-1, 1, :3] - rows[:, 1:, 0, :3])) < 0.0001
        profile = np.concatenate((rows[:, :, 0], rows[:, -1:, 1]), axis=1)
        # Preserve severe chips and the warped edges. Don't subdivide straight runs.
        widths = np.linalg.norm(profile[:, 2, :3] - profile[:, 4, :3], axis=1)
        keep = {0, len(profile) - 1}
        while True:
            errors = np.zeros(len(profile))
            for a, b in zip(sorted(keep), sorted(keep)[1:]):
                u = profile[a : b + 1, 0, axis]
                t = (u - u[0]) / (u[-1] - u[0])
                errors[a : b + 1] = np.abs(
                    widths[a : b + 1] - widths[a] * (1 - t) - widths[b] * t
                )
            idx = int(errors.argmax())
            if errors[idx] < (0.007 if floor else 0.008) or len(keep) >= (
                10 if floor else 5
            ):
                break
            keep.add(idx)
        for a, b in zip(sorted(keep), sorted(keep)[1:]):
            for l, r in [(0, 2), (2, 4), (4, 6)]:
                q = profile[[a, b, b, a], [r, r, l, l]].copy()
                if l == 2:
                    q[:, 3:6] = arr[a, 2, 0, 3:6]

                yield oriented(q, arr[a, l, 0, 3:6])


def small_parts(f, mode):
    # A beam is a run of quads followed by two equal ring caps.
    k = 0
    for i, a in enumerate(f):
        m = len(a)
        if i < k or m < 5 or i + 1 >= len(f) or len(f[i + 1]) != m:
            continue
        start = i - m
        if start < k or any(len(q) != 4 for q in f[start:i]):
            continue
        yield from f[k:start]
        k = i + 2
        if mode == "nail":
            if m != 6:
                yield f[i + 1][::2]
        elif (mode == "wires" and m in (5, 6, 7)) or (mode == "box" and m == 8):
            if mode == "box":
                for l in range(0, 8, 2):
                    q = f[start + l].copy()
                    y = f[start + l + 1]
                    assert np.allclose(q[:2, :3], y[[3, 2], :3])
                    q[:2, :3] = y[:2, :3]
                    yield oriented(q, f[start + l][0, 3:6] + y[0, 3:6])
                yield a[::2]
                yield f[i + 1][::2]
            elif m == 7:
                yield f[i + 1][::2]
            else:
                yield from f[start:i]
        else:
            yield from f[start:k]
    yield from f[k:]


def stones(f):
    # Fans of raised chips. Use their base perimeter and retain the actual peak.
    k = 0
    while k < len(f):
        if len(f[k]) != 3 or k + 1 >= len(f) or len(f[k + 1]) != 4:
            yield f[k]
            k += 1
            continue
        start = k
        while k + 1 < len(f) and len(f[k]) == 3 and len(f[k + 1]) == 4:
            k += 2
        j = start
        while j < k:
            tri = f[j]
            last = j + 2
            while (
                last < k
                and np.min(
                    np.linalg.norm(f[last][:, None, :3] - tri[None, :, :3], axis=2)
                )
                < 1e-7
            ):
                last += 2
            if last - j < 8:
                yield from f[j:last]
            else:
                center = next(
                    (
                        a
                        for a in tri
                        if np.min(np.linalg.norm(f[j + 4][:, :3] - a[:3], axis=1))
                        < 1e-7
                    ),
                    None,
                )
                if center is None:
                    yield from f[j:last]
                else:
                    for q in f[j + 1 : last : 2]:
                        base = q[np.argsort(q[:, 1])[:2]]
                        yield oriented(np.stack([*base, center]), [0, 1, 0])
            j = last


def beads(f):
    # Keep the crown and one bevel on each side of the window bead.
    for k in range(0, len(f), 7):
        yield f[k + 3]
        for j, end in [(2, 0), (4, 6)]:
            q = f[k + j].copy()
            shared = (
                np.min(
                    np.linalg.norm(q[:, None, :3] - f[k + 3][None, :, :3], axis=2),
                    axis=1,
                )
                < 1e-6
            )
            assert sum(shared) == 2
            q[~shared] = f[k + end][~shared]
            yield oriented(q, f[k + 3][0, 3:6])


def simplify(name, i, f):
    if name == "runner":
        return runner(f)
    if name == "boards":
        if i in (0, 2):
            return boards(f, i == 0)
        if i == 1:
            return small_parts(f, "nail")
    if (name, i) in [("paper", 10), ("fall", 6), ("entry", 2)]:
        return small_parts(f, "box")
    if name == "paper" and i == 7:
        return beads(f)
    if name == "paper" and i == 4:
        return small_parts(f, "wires")
    if name == "paper" and i == 11:
        return small_parts(f, "nail")
    if (name, i) in [("drift", 3), ("paper", 6)]:
        start, n = (356, 376) if name == "drift" else (0, 138)
        return (
            f[:start]
            + [f[k] for k in range(start, start + n * 5) if (k - start) % 5 < 3]
            + f[start + n * 5 :]
        )
    if name == "pail" and i == 0:
        # 36 sectors, retain rolled rim, folds and seam.
        a = np.array(f).reshape(72, 25, 4, 15)
        rings = [0, 2, 3, 4, 6, 7, 8, 10, 11, 13, 14, 15, 16, 18, 20, 22, 23, 24, 25]
        return [
            np.array([a[j, b - 1, 0], a[j + 1, b - 1, 1], a[j + 1, l, 2], a[j, l, 3]])
            for j in range(0, 72, 2)
            for l, b in itertools.pairwise(rings)
        ]
    if name == "pail" and i == 2:
        return small_parts(f, "wires")
    if (
        (name == "fall" and i != 1)
        or (name == "drift" and i in (1, 4))
        or (name == "paper" and i == 5)
    ):
        return stones(f)
    return f


def process(src, dst):
    c = dict(chunks(src.read_bytes()))
    batches = {}
    name = src.stem[6:]
    for i, ch in chunks(c[9]):
        obj = dict(chunks(ch))
        p, t = geo(obj)
        fs = list(simplify(name, i, polys(p, t)))
        batches.setdefault(obj[2], (obj, []))[1].extend(fs)
    children = {}
    count = 0
    for obj, fs in batches.values():
        if not fs:
            continue
        p = np.vstack(fs)
        assert np.isfinite(p).all()
        idx = []
        k = 0
        for f in fs:
            idx.extend((k, k + j - 1, k + j) for j in range(2, len(f)))
            k += len(f)
        verts, inv = np.unique(p, axis=0, return_inverse=True)
        t = inv.reshape(-1)[np.asarray(idx)]
        a, b, d = verts[t, :3].transpose(1, 0, 2)
        valid = np.linalg.norm(np.cross(b - a, d - a), axis=1) > 1e-10
        t = t[valid]
        count += len(t)
        assert len(verts) < 65536
        low = verts[:, :3].min(0)
        high = verts[:, :3].max(0)
        obj[1] = obj[1][:4] + st.pack(
            "<10f", *low, *high, *((low + high) / 2), np.linalg.norm(high - low) / 2
        )
        obj[3] = obj[3][:4] + st.pack("<I", len(verts)) + verts.astype("<f4").tobytes()
        obj[4] = st.pack("<I", t.size) + t.astype("<u2").tobytes()
        children[len(children)] = mk(obj)
    c[9] = mk(children)
    with dst.open("xb") as stream:
        stream.write(mk(c))
    print(name, count, len(children))
    return count


def rebuild(output):
    # This topology-dependent recipe only accepts the immutable detailed reference.
    root = Path(__file__).resolve().parents[2]
    prefix = "mod_overrides/gunslinger/gamedata/meshes/cordon_hd/"
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory() as folder:
        total = 0
        for name in (
            "boards",
            "drift",
            "entry",
            "fall",
            "motes",
            "pail",
            "paper",
            "runner",
        ):
            f = Path(folder) / ("porch_" + name + ".ogf")
            f.write_bytes(
                subprocess.check_output(
                    ["git", "show", "fb2fe01:" + prefix + f.name], cwd=root
                )
            )
            total += process(f, output / f.name)
        if total != 33189:
            raise ValueError(total)
        print("Triangles:", total)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        type=Path,
        help="New directory for optimized meshes. Rebake contacts in staging afterwards.",
    )
    rebuild(parser.parse_args().output)
