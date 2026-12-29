"""Build an isolated woven runner, with full stitching or coarse test geometry."""

import argparse
import itertools
import math
from pathlib import Path

import numpy as np
from mesh import M, X, Y, Z, face, rng, save, unit


def build(output, origin, full):
    C, F, B = origin

    def P(x, y, z):
        return np.array([C + x, F + y, B - z])

    rng.seed(249)
    R = rng.uniform
    flax = 0

    def rug(u, v):
        x = (u - 0.5) * 1.13 + 0.036 + (v - 0.5) * 0.044 + 0.004 * math.sin(v * 64)
        z = (
            0.175
            + v * 0.802
            + 0.026 * math.sin(6 * u)
            + 0.008 * math.cos(21 * u)
            + 0.003 * math.sin(u * 118)
        )

        def ridge(d, b):
            return math.exp(-((d / b) ** 2))

        y = 0.015 + 0.002 * math.cos(x * 43 + z * 6) + 0.003 * math.sin(x * 34 - z * 11)
        y += (
            0.083
            * ridge(u - 0.764 + 0.18 * v + 0.04 * math.sin(6 * v), 0.030)
            * abs(v) ** 1.65
        )
        y += (
            0.046
            * ridge(v - 0.62 + 0.26 * math.sin(4 * u), 0.062)
            * math.sin(4 * u) ** 2
        )
        y += 0.025 * ridge(v - 0.12 - 0.09 * math.cos(5 * u), 0.042) * u
        y += 0.018 * ridge(u - 0.193 - 0.04 * math.sin(5 * v), 0.021) * (1 - v) ** 2
        y += 0.010 * ridge(u - 0.30 - v * 0.118, 0.019) * v + 0.016 * ridge(
            v - 0.94 - 0.04 * math.cos(17 * u), 0.022
        ) * (1 - u)
        edge = max(0, 1 - min(u, 1 - u, v, 1 - v) * 23)
        y += 0.0031 * edge * (1 + math.sin(u * 67 + v * 62)) + 0.0012 * math.sin(
            104 * u + 4 * v
        ) * math.sin(v * 76)
        return P(x, max(y, 0.013), z)

    nx, ny = (104, 78) if full else (34, 22)
    for i in range(nx):
        for j in range(ny):
            uv = [
                (x / nx, y / ny)
                for x, y in [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]
            ]
            pts = [rug(*t) for t in uv]
            face(flax, pts, Y, uv)
            for k, b in enumerate([j == 0, i == nx - 1, j == ny - 1, i == 0]):
                if b:
                    p = pts[k]
                    q = pts[(k + 1) % 4]
                    face(
                        flax,
                        [p, q, q - Y * 0.004, p - Y * 0.004],
                        p - P(0.04, 0.01, 0.57),
                    )
    # continuous normals on the woven surface
    vs = M[flax][0]
    for p in vs:
        u, t = p[6:]
        if p[4] > 0.38 and 0 <= u <= 1 and 0 <= t <= 1:
            p[3:6] = unit(
                np.cross(
                    rug(u + 0.002, t) - rug(u - 0.002, t),
                    rug(u, t + 0.002) - rug(u, t - 0.002),
                )
            )

    # Bound edges, repaired in places with coarse cotton running stitches.
    def stitch(path, width, shade):
        for j, (a, b) in enumerate(itertools.pairwise(path)):
            right = unit(np.cross(Y, b - a)) * width
            for k in [-1, 1]:
                r = right * k
                face(
                    flax,
                    [a + r, b + r, b + Y * width, a + Y * width],
                    r + Y * width,
                    [
                        (0.36, shade),
                        (0.37, shade),
                        (0.37, shade + 0.006),
                        (0.36, shade + 0.006),
                    ],
                )

    for side in [0, 1] if full else []:
        for j in range(88):
            u = j / 88
            if (side and 23 < j < 28) or j % 27 == 0:
                continue
            path = [
                rug(u + t / 88, side + (1 - 2 * side) * (0.012 + 0.004 * t))
                + Y * (0.0014 + 0.002 * math.sin(t * 3.6))
                for t in [0, 0.39, 0.83]
            ]
            stitch(path, 0.0016, 0.178)
        for j in range(126):
            t = (j + 0.3) / 126
            a = rug(side, t)
            if j % 26 == 0:
                continue
            sign = side * 2 - 1
            length = R(0.034, 0.087) * (0.76 + 0.22 * math.cos(t * 27))
            if 0.44 < t < 0.62 and side:
                length *= 0.47
            bend = R(-0.011, 0.011) + 0.007 * math.sin(21 * t)
            for q in [-1, 1]:
                arc = []
                for f in [0, 0.31, 0.63, 1]:
                    p = (
                        a
                        + X * sign * length * f
                        + Z * (bend * f + 0.0013 * q * math.cos(7 * f + j))
                    )
                    p[1] = (
                        F
                        + 0.0104
                        + (a[1] - F - 0.0104) * (1 - f) ** 3
                        + 0.0016 * math.sin(5 * f + j) ** 2
                    )
                    arc.append(p)
                stitch(arc, 0.0012, 0.81 if j % 7 else 0.08)
            stitch(
                [
                    a + Y * 0.001,
                    a - X * sign * 0.005 + Y * 0.003,
                    a - X * sign * 0.009 + Y * 0.001,
                ],
                0.0018,
                0.105,
            )
    if full:
        for u, t in [
            (0.25, 0.98),
            (0.325, 0.97),
            (0.909, 0.96),
            (0.91, 0.52),
            (0.08, 0.37),
            (0.57, 0.16),
        ]:
            for i in range(6):
                a = u + R(-0.021, 0.021)
                b = t + R(-0.009, 0.01)
                path = [
                    rug(a + f * 0.035, b + 0.003 * math.sin(f * 6))
                    + Y * (0.001 + 0.004 * math.sin(f * 3.14))
                    for f in [0, 0.33, 0.66, 1]
                ]
                stitch(path, 0.00096, 0.27)

    pos = save(
        output,
        {flax: "cordon_hd/porch_linen"},
        {flax: (-112, 160) if full else (-64, 80)},
    )
    print(output.stem, *pos, "0 hd=15")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--origin", nargs=3, type=float, required=True)
    parser.add_argument(
        "--full",
        action="store_true",
        help="Veranda-specific PBR profile with modeled fringe",
    )
    args = parser.parse_args()
    build(args.output, args.origin, args.full)
