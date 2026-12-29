"""Back room of the east veranda. Pass a fresh output directory and the
extracted equipments folder (gasmask1.ogf, item_rukzak.ogf). Y up, metres
from the left window wall corner. Positive depth goes towards the doorway.
"""

import sys, math, random
from pathlib import Path
import numpy as np
from mesh import X, Y, Z, M, block, beam, face, save, geo, chunks

out, assets = map(Path, sys.argv[1:])
out.mkdir(parents=True, exist_ok=True)
rng = random.Random(2471)
R = rng.uniform
mat = dict(
    iron="mtl/mtl_bunkertruba",
    f="cordon_hd/porch_floor",
    w="wood/wood_stolb_iov",
    oak="cordon_hd/oak",
    rust="mtl/mtl_rja_iov_01",
    z="cordon_hd/porch_zinc",
    canvas="prop/prop_brezent",
    cloth="cordon_hd/porch_linen",
    map="prop/prop_map",
    page="prop/prop_book_list",
    lime="ston/ston_beton_iov_dirt_01",
    mask="item/item_gazmask1",
    pack="act/act_ryukzak",
    leaf="grnd/grnd_leaves",
    paint="wood/wood_paint_iov02",
)
rows = []


def P(x, y, d):
    return np.array([-172.283 + x, -20.0047 + y, -128.31 - d])


def put(name, p, hd, yaw=0):
    rows.append(
        name.replace("/", chr(92)).ljust(44)
        + " ".join(f"{v:.5f}" for v in p)
        + f" {yaw} hd={hd}"
    )


def done(name, dist):
    n = "refuge_" + name
    o = save(
        out / (n + ".ogf"),
        mat,
        {"f": (-112, 136), "cloth": (-112, 160), "z": (-112, 168)},
    )
    put("cordon_hd/" + n, o, dist)


def rod(k, a, b, w, n=10):
    beam(k, a, b, w, sides=n)


def B(k, x, y, d, a, b, c):
    block(k, P(x, y, d), [a, b, c])


def gear(key, name, origin, axes):
    # Rigid pose for the two inventory meshes on the wall and under the desk.
    for _, child in chunks(dict(chunks((assets / (name + ".ogf")).read_bytes()))[9]):
        v, t = geo(dict(chunks(child)))
        a, b = M.setdefault(key, ([], []))
        b.extend(t.astype(int) + len(a))
        a.extend(np.c_[v[:, :3] @ axes + origin, v[:, 3:6] @ axes, v[:, 12:14]])


# L-shaped floor, beveled edges and joints, grain along the approach.
for j in range(27):
    x = 0.06 + j * 5.905 / 27
    width = 5.905 / 27
    for l, r, end in [
        (x, min(x + width, 4.04), 4.137),
        (max(x, 4.04), x + width, 3.117),
    ]:
        if r - l < 0.005:
            continue
        cuts = [0.06, R(1.2, 2.7), end]
        for a, b in zip(cuts, cuts[1:]):
            u = (j % 8) * 0.125 + 0.004
            v = R(0, 0.9)
            edges = [
                (l + 0.001, -0.006),
                (l + 0.004, 0),
                (r - 0.004, 0),
                (r - 0.001, -0.006),
            ]
            for q, e in zip(edges, edges[1:]):
                pts = [
                    (x, y, d)
                    for d, (x, y) in [
                        (a + 0.001, q),
                        (a + 0.001, e),
                        (b - 0.001, e),
                        (b - 0.001, q),
                    ]
                ]
                face(
                    "f",
                    [P(*p) for p in pts],
                    Y,
                    [(u + (x - l) * 0.535, v + (b - d) * 0.34) for x, y, d in pts],
                )
for x in [1.175, 3.175]:
    B("paint", x, 0.87, 0.047, 1.12, 0.043, 0.092)
    B("w", x, 0.837, 0.032, 1.025, 0.027, 0.062)
    for s in [-1, 1]:
        B("paint", x + s * 0.466, 1.526, 0.021, 0.042, 1.312, 0.03)
    B("paint", x, 2.201, 0.021, 1.01, 0.051, 0.03)
done("planks", 15)

# Workbench
for x in [0.245, 1.735]:
    for d in [0.204, 0.827]:
        B("w", x, 0.365, d, 0.065, 0.73, 0.065)
    B("w", x, 0.675, 0.515, 0.043, 0.097, 0.58)
for d in [0.201, 0.83]:
    B("w", 0.99, 0.663, d, 1.445, 0.116, 0.039)
for j in range(4):
    B("w", 0.99, 0.745, 0.23 + j * 0.19, 1.68, 0.05, 0.188)
B("w", 0.99, 0.203, 0.21, 1.45, 0.065, 0.033)
for x in [0.245, 1.735]:
    for y in [0.638, 0.688]:
        rod("rust", P(x, y, 0.857), P(x, y, 0.864), 0.011, 6)
done("desk", 14)
put("physics/decor/priemnik_gorizont", P(0.437, 0.77, 0.626), 10, -11)
put("cordon_hd/oil_lamp", P(0.79, 0.77, 0.345), 10)
put("cordon_hd/kitchen_krujka", P(1.67, 0.769, 0.602), 8, 24)
gear("pack", "item_rukzak", P(0.54, 0.246, 0.625), [X, -Z, Y])
gear("mask", "gasmask1", P(0.281, 1.278, 0.086), [Y, -Z, -X])
# hanging webbing
for s in [-1, 1]:
    a = P(0.281, 1.68, 0.052)
    b = P(0.281 + s * 0.139, 1.435, 0.092)
    beam("canvas", a, b, 0.016, 0.006)
    beam("canvas", b, P(0.281 + s * 0.121, 1.384, 0.089), 0.016, 0.006)
rod("rust", P(0.281, 1.678, 0), P(0.281, 1.678, 0.07), 0.016)
done("gear", 9)


def paper(k, x, y, d, a, b, t):
    def spot(i, j):
        u = (i - 0.5) * a
        v = (j - 0.5) * b
        return P(
            x + u * math.cos(t) - v * math.sin(t),
            y + 0.002 + 0.005 * abs(math.sin(i * math.pi * 2)) + 0.002 * j,
            d + u * math.sin(t) + v * math.cos(t),
        )

    for i in range(8):
        uv = [((i + h) / 8, j) for h, j in [(0, 0), (1, 0), (1, 1), (0, 1)]]
        face(k, [spot(*p) for p in uv], Y, uv)


paper("map", 1.113, 0.77, 0.632, 0.72, 0.43, -0.115)
paper("page", 1.51, 0.77, 0.287, 0.279, 0.205, 0.04)
rod("w", P(1.298, 0.784, 0.761), P(1.414, 0.782, 0.657), 0.009, 6)


def can(x, y, d):
    o = P(x, y, d)
    rod("z", o, o + Y * 0.117, 0.089, 14)
    for h in [0.004, 0.113]:
        rod("rust", o + Y * h, o + Y * (h + 0.004), 0.094, 14)


for p in [
    (0.117, 0, 0.986),
    (0.998, 0.77, 0.274),
    (0.127, 0, 1.103),
    (0.117, 0.117, 0.986),
]:
    can(*p)
done("notes", 7.5)

# Folding camp bed, sagging canvas, tied pillow and quilt with hanging hem
for d in [0.247, 0.997]:
    rod("z", P(1.962, 0.417, d), P(4.137, 0.417, d), 0.033)
for x in [2.037, 3.017, 4.041]:
    for s in [-1, 1]:
        rod(
            "z",
            P(x, 0.414, 0.622 + s * 0.362),
            P(x, 0.023, 0.622 - s * 0.321),
            0.025,
            8,
        )
        rod(
            "rust",
            P(x - 0.047, 0.018, 0.622 - s * 0.321),
            P(x + 0.047, 0.018, 0.622 - s * 0.321),
            0.036,
            8,
        )
    rod("rust", P(x - 0.026, 0.209, 0.622), P(x + 0.026, 0.209, 0.622), 0.047)
for x in [1.989, 4.109]:
    rod("z", P(x, 0.414, 0.237), P(x, 0.414, 1.007), 0.031)


def fabric(k, n, m, surface, thickness):
    for i in range(n):
        for j in range(m):
            uv = [
                ((i + a) / n, (j + b) / m) for a, b in [(0, 0), (1, 0), (1, 1), (0, 1)]
            ]
            pts = [surface(*pair) for pair in uv]
            normal = np.cross(pts[3] - pts[0], pts[1] - pts[0])
            face(k, pts, normal, uv)
            for e, b in enumerate([j == 0, i == n - 1, j == m - 1, i == 0]):
                if b:
                    a, c = pts[e], pts[(e + 1) % 4]
                    face(
                        k,
                        [a, c, c - thickness * Y, a - thickness * Y],
                        np.cross(c - a, Y),
                    )


def bed(u, v):
    return P(
        1.997 + 2.108 * u,
        0.448
        + 0.014 * math.sin(24 * u + v * 3) * math.sin(v * math.pi)
        - 0.037 * math.sin(v * math.pi),
        0.241 + 0.759 * v,
    )


fabric("canvas", 22, 10, bed, 0.027)


def pillow(u, v):
    h = math.sin(u * math.pi) * math.sin(v * math.pi)
    return P(
        2.035 + 0.438 * u + 0.048 * v,
        0.478 + 0.128 * h**0.47 + 0.011 * math.cos(23 * v + u * 9),
        0.298 + 0.628 * v,
    )


fabric("cloth", 14, 12, pillow, 0.047)


def quilt(u, v):
    x = 2.283 + 1.788 * u + 0.13 * v * (1 - u) + 0.024 * math.sin(13 * v)
    d = 0.248 + v * (
        0.698 + 0.35 * math.exp(-(((u - 0.193) / 0.168) ** 2)) + 0.04 * math.sin(11 * u)
    )
    drop = max(0, d - 0.972)
    y = (
        0.498
        + 0.107 * math.exp(-((u / 0.16) ** 2))
        + 0.017 * math.cos(21 * u + v * 7 + math.sin(11 * v))
        + 0.014 * math.sin(22 * v + 6 * u + 1.7 * math.sin(8 * u))
        + 0.042 * math.exp(-(((v - 0.64 + 0.19 * math.sin(9 * u)) / 0.071) ** 2))
        + 0.008 * math.sin(62 * u - 5 * v)
        - 0.006 * math.cos(53 * v)
    )
    return P(x, y - drop * 1.08, d - drop * 0.79 + 0.013 * math.sin(42 * u))


fabric("canvas", 39, 22, quilt, 0.032)
done("cot", 14)


def fold(u, v):
    return quilt(0.232 * u + 0.046 * v, v) + Y * (
        0.039 + 0.013 * math.sin(14 * u + v) + 0.006 * math.cos(v * 24)
    )


fabric("cloth", 10, 20, fold, 0.041)
for i in [0, 1]:
    for j in range(20):
        rod("canvas", fold(i, j / 20), fold(i, (j + 1) / 20), 0.009, 5)
done("throw", 8.5)

# Iron stove, flue elbow and warming plate
x = 5.364
d = 0.684
for s in [-1, 1]:
    for t in [-1, 1]:
        B("rust", x + s * 0.17, 0.094, d + t * 0.17, 0.045, 0.188, 0.045)


def drum(y, h, r, k="rust", n=24):
    rod(k, P(x, y, d), P(x, y + h, d), 2 * r, n)


drum(0.165, 0.675, 0.298, "iron")
for y in [0.161, 0.215, 0.361, 0.695, 0.823]:
    drum(y, 0.022, 0.314)
drum(0.846, 0.014, 0.326)
drum(0.86, 0.012, 0.195)
drum(0.872, 1.415, 0.095, "iron", 16)
for y in [0.873, 1.38, 1.951, 2.272]:
    drum(y, 0.04, 0.108, n=16)
for j in range(5):

    def bend(i):
        a = i * math.pi / 10
        return P(x, 2.286 + 0.161 * math.sin(a), d - 0.161 * (1 - math.cos(a)))

    rod("iron", bend(j), bend(j + 1), 0.193, 16)
rod("iron", bend(5), P(x, 2.447, 0), 0.19, 16)
rod("rust", P(x, 2.447, 0.047), P(x, 2.447, 0), 0.292, 16)
for y, h, b in [(0.276, 0.086, 0.213), (0.527, 0.268, 0.343)]:
    B("iron", x, y, 0.987, b, h, 0.061)
    for s in [-1, 1]:
        B("rust", x, y + s * h * 0.435, 1.023, b, 0.013, 0.016)
        rod(
            "z",
            P(x + b * 0.451, y + s * 0.31 * h - 0.021, 1.024),
            P(x + b * 0.451, y + s * 0.31 * h + 0.021, 1.024),
            0.017,
        )
    rod("rust", P(x - 0.063, y, 1.012), P(x - 0.063, y, 1.078), 0.024)
    rod("z", P(x - 0.063, y, 1.078), P(x - 0.168, y - 0.014, 1.078), 0.022)
done("stove", 15)
# Short split logs, a pail and ash
for j in range(6):
    x = 5.478 + (j % 3) * 0.127 + (j // 3) * 0.021
    y = 0.068 + (j // 3) * 0.112
    a = P(x, y, 1.28 + R(-0.08, 0.04))
    b = a - Z * 0.39 + X * R(-0.095, 0.025)
    rod("w", a, b, 0.127, 7)
    rod("oak", b, b - Z * 0.004, 0.115, 7)
# Thin tapered bucket, turned rim, open interior.
o = P(4.524, 0, 0.562)
for i in range(16):
    a, b = [
        X * math.cos(j * math.pi / 8) + Z * math.sin(j * math.pi / 8)
        for j in [i, i + 1]
    ]
    side = [
        o + a * 0.12,
        o + b * 0.12,
        o + b * 0.162 + Y * 0.32,
        o + a * 0.162 + Y * 0.32,
    ]
    face("z", side, a)
    face("iron", [p - a * 0.003 for p in side], -a)
    rod("rust", side[2], side[3], 0.012, 5)
    face("iron", [o, side[0], side[1]], Y)
for i in range(10):

    def bail(j):
        return (
            o
            + Y * 0.287
            + 0.165
            * (
                X * math.cos(j * math.pi / 10)
                + (-Y * 0.67 - Z * 0.81) * math.sin(j * math.pi / 10)
            )
        )

    rod("rust", bail(i), bail(i + 1), 0.007, 5)
done("logs", 9)

# Ragged plaster exposing horizontal laths on the original wallpaper.
edges = []
for i in range(40):
    f = i / 39
    mid = 4.52 + 0.33 * f + 0.042 * math.sin(f * 11)
    width = 0.239 * math.sin(math.pi * f) ** 0.47 * (1.13 + 0.31 * math.sin(f * 6))
    edges.append([mid + s * (width + R(0.007, 0.047)) for s in [-1, 1]])
for i in range(39):
    low = 0.324 + i * 0.044
    high = low + 0.044
    left, right = edges[i]
    l, r = edges[i + 1]
    u = 0.32 + (i // 3) * 0.037
    v = (i % 3) * 0.044
    face(
        "w",
        [
            P(left, low, 0.014),
            P(right, low, 0.014),
            P(r, high - 0.001, 0.014),
            P(l, high - 0.001, 0.014),
        ],
        -Z,
        [(u, v), (u + 0.44, v), (u + 0.44, v + 0.043), (u, v + 0.043)],
    )
    for side, a, b in [(-1, left, l), (1, right, r)]:
        lip = R(0.006, 0.057)
        face(
            "lime",
            [
                P(a, low, 0.019),
                P(b, high, 0.019),
                P(b + side * 0.019, high, 0.003),
                P(a + side * lip, low, 0.003),
            ],
            -Z,
        )
        if rng.random() < 0.26:
            face(
                "page",
                [
                    P(a, low, 0.02),
                    P(b, high, 0.02),
                    P(a - side * lip, low - 0.037, 0.063),
                ],
                -Z,
            )
done("patch", 10)
for j in range(8):
    x, d = rng.choice([(0.32, 1.56), (0.46, 3.457), (5.24, 1.947), (3.741, 0.71)])
    paper(
        "page",
        x + R(-0.128, 0.197),
        0.001 * j,
        d + R(-0.307, 0.312),
        R(0.147, 0.284),
        0.157,
        R(-1, 1),
    )
for j in range(276):
    x, d = rng.choice(
        [
            (0.25, 1.494),
            (0.344, 3.392),
            (5.456, 2.61),
            (0.344, 2.461),
            (5.25, 1.672),
            (4.71, 0.823),
            (1.34, 1.04),
            (3.719, 0.608),
        ]
    )
    x = min(5.862, max(0.146, x + R(-0.55, 0.55)))
    d = max(0.123, d + R(-0.52, 0.52))
    o = P(x, 0.002, d)
    r = R(0.012, 0.077)
    a = R(-3, 3)
    u = (X * math.cos(a) + Z * math.sin(a)) * r
    v = np.cross(u, Y) * R(0.31, 0.82)
    k = rng.choice(["w", "lime", "lime", "leaf"])
    pts = [o + u, o + v, o - u, o - v]
    for i in range(4):
        face(k, [pts[i - 1], pts[i], o + Y * r * 0.39], Y)
done("litter", 7.5)
(out / "refuge.txt").write_text("\n".join(rows) + "\n", encoding="ascii")
