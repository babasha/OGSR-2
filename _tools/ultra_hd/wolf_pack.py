"""Wolf's field pack. Dimensions in mm relative to the character's bind pose."""

import itertools
from math import cos, exp, pi, sin

import numpy as np

CANVAS, TAN, HIDE, STEEL = range(4)


def build(drape):
    points, uvs, faces = [], [], []

    def grid(rows, mat, flip=False):
        a = np.asarray(rows, float)
        h, w = a.shape[:2]
        idx = np.arange(h * w).reshape(h, w) + len(points)
        points.extend(a.reshape(-1, 3))
        # Parameterize by measured arc lengths. Never sample quadrant borders.
        for axis in (1, 0):
            ds = np.linalg.norm(np.diff(a, axis=axis), axis=2).mean(axis=1 - axis)
            coord = np.r_[0, np.cumsum(ds)]
            coord = (coord - 0.5 * coord[-1]) * (0.46 / max(195, coord[-1])) + 0.25
            if axis:
                u = coord
            else:
                v = coord
        uvs.extend(
            np.stack(np.meshgrid(u + 0.5 * (mat % 2), v + 0.5 * (mat // 2)), 2).reshape(
                -1, 2
            )
        )
        for r, s in itertools.pairwise(idx):
            for j in range(w - 1):
                for tri in [(r[j], r[j + 1], s[j]), (s[j], r[j + 1], s[j + 1])]:
                    faces.append(tri[::-1] if flip else tri)

    def tube(path, r, mat, sides=7):
        p = np.array(path, float)
        axis = np.gradient(p, axis=0)
        axis /= np.linalg.norm(axis, axis=1)[:, None]
        rings = []
        up = np.eye(3)[np.argmin(abs(axis[0]))]
        for q, d in zip(p, axis):
            up = up - d * (d @ up)
            up /= np.linalg.norm(up)
            side = np.cross(d, up)
            rings.append(
                [
                    q + r * (cos(t) * up + sin(t) * side)
                    for t in np.linspace(0, 2 * pi, sides + 1)
                ]
            )
        grid(rings, mat)

    def strip(rows, mat, depth=(0, 0, 3)):
        a = np.asarray(rows, float)
        b = a - np.array(depth)
        grid(a, mat)
        grid(b, mat, True)
        grid(np.stack((b[:, 0], a[:, 0]), 1), mat)
        grid(np.stack((a[:, -1], b[:, -1]), 1), mat)
        grid([b[-1], a[-1]], mat, True)
        grid([a[0], b[0]], mat, True)

    def shell(base, top, rx, rz, cz, mat, mode, n, m):
        rings = []
        for t in np.linspace(0, 1, m + 1):
            ring = []
            for theta in np.linspace(-pi, pi, n + 1):
                a, b = sin(theta), cos(theta)
                # Rounded, slightly sagging rectangular section with gathered sides.
                x = a / (a**4 + b**4) ** 0.25
                z = b / (a**4 + b**4) ** 0.25
                y = base + (top - base) * t
                f = sin(pi * t)
                shrink = 0.09 * (exp(-t * 22) + exp((t - 1) * 22))
                if mode == "body":
                    cinch = sum(exp(-(((y - k) / 16) ** 2)) for k in (1202, 1360))
                    width = rx * (1 - shrink - 0.17 * t**3) - 3 * cinch
                    dart = sin(15 * theta + 3 * t + sin(9 * t)) + 0.45 * sin(
                        28 * theta - 5 * t
                    )
                    pinch = exp(
                        -(((abs(theta) - 1.42 + 0.25 * sin(5 * t)) / 0.115) ** 2)
                    )
                    xx = x * (
                        width
                        + f
                        * (
                            (8 * dart + 4 * sin(20 * t + theta) - 17 * pinch)
                            * (1 - 0.76 * cinch)
                        )
                    ) + 4 * sin(4 * t)
                    zz = cz + z * (
                        rz * (1 - shrink)
                        + f * (6 * dart + 3 * sin(24 * t + 4 * theta))
                        - 2 * cinch
                    )
                    yy = y + 5 * sin(3 * theta + 4 * t) + 3 * sin(5 * theta)
                elif mode == "pocket":
                    fold = sin(12 * x + 5 * t) + 0.6 * sin(22 * x - 8 * t)
                    xx = rx * x * (1 - shrink + 0.035 * sin(9 * t + theta))
                    yy = y + 4 * sin(3 * theta + t) - 4 * (1 - x * x)
                    crease = exp(-(((x + 0.70 - 0.38 * t) / 0.105) ** 2)) + exp(
                        -(((x - 0.77 + 0.4 * t) / 0.095) ** 2)
                    )
                    zz = (
                        cz
                        + rz * z * (1 - shrink)
                        + z
                        * f
                        * (
                            5 * fold
                            + 3 * sin(18 * t + 5 * x)
                            + 7 * (1 - x * x)
                            - 13 * crease
                        )
                    )
                else:
                    xx = rx * x * (1 - shrink)
                    yy = y + 3 * sin(3 * theta) + 2 * sin(5 * theta)
                    zz = (
                        cz
                        + rz * z * (1 - shrink)
                        + 2 * sin(6 * theta + 4 * t)
                        + 3 * sin(10 * t + 2 * theta) * f
                    )
                ring.append([xx, yy, zz])
            rings.append(ring)
        grid(rings, mat)
        for end, sign in [(rings[0], -1), (rings[-1], 1)]:
            p = np.array(end)
            c = np.array([0, np.mean(p[:, 1]) + sign * 6, cz])
            grid([p, c + 0.55 * (p - c), c + 0.005 * (p - c)], mat, sign < 0)
            # Close the tiny centre with a fan.
            start = len(points) - len(p)
            for j in range(1, len(p) - 2):
                tri = (start, start + j + 1, start + j)
                faces.append(tri if sign > 0 else tri[::-1])
        return np.array(rings)

    body = shell(1123, 1538, 166, 84, 184, CANVAS, "body", 80, 46)
    boot = shell(1108, 1161, 171, 90, 184, HIDE, "base", 80, 9)
    pocket = shell(1165, 1346, 131, 42, 279, CANVAS, "pocket", 72, 28)
    for edge in (boot[-1], boot[2], pocket[1], body[2]):
        tube(edge, 2, HIDE if edge[0, 1] < 1164 else CANVAS)
    for side in (-1, 1):
        tube(body[:, 40 + side * 13], 2.1, CANVAS)
        tube(pocket[:, 36 + side * 10], 1.8, CANVAS)

    def lid(width, profile, amount):
        rows = []
        for k, (y, z) in enumerate(profile):
            t = k / (len(profile) - 1)
            row = []
            for x in np.linspace(-1, 1, 53):
                edge = x**6
                wave = (
                    sin(9 * x + 3 * t)
                    + 0.5 * sin(16 * x - 7 * t)
                    + 0.25 * sin(27 * x + 5 * t)
                )
                row.append(
                    [
                        width
                        * x
                        * (1 - 0.16 * t - 0.055 * edge + 0.025 * sin(10 * t + 2 * x)),
                        y
                        + (12 * edge + 4 * sin(4 * x + 1)) * (1 - t)
                        + amount * wave * t,
                        z
                        - (22 if width == 155 else 29) * edge
                        + amount
                        * (
                            wave * (1 - 0.6 * t)
                            + 1.35 * sin(9 * x - 10 * t) * edge
                            - 1.6 * exp(-(((abs(x) - 0.48 - 0.36 * t) / 0.078) ** 2))
                        )
                        + 4 * sin(t * 11 + x * 2),
                    ]
                )
            rows.append(row)
        rows = drape("lid" if width == 177 else "flap", np.array(rows))
        strip(rows, CANVAS, (0, 2, 3))
        a = np.array(rows)
        tube(a[0], 2.3, CANVAS)
        for j in (0, -1):
            tube(a[:, j], 2, CANVAS)
        tube(a[1] + [0, 0, 1], 0.85, CANVAS)

    lid(
        177,
        [
            (1432, 300),
            (1437, 301),
            (1447, 298),
            (1460, 300),
            (1475, 299),
            (1492, 298),
            (1512, 295),
            (1525, 291),
            (1537, 282),
            (1546, 267),
            (1551, 246),
            (1553, 223),
            (1554, 198),
            (1551, 170),
            (1545, 147),
            (1530, 131),
            (1505, 127),
        ],
        6,
    )
    lid(
        155,
        [
            (1261, 341),
            (1266, 342),
            (1280, 340),
            (1298, 341),
            (1315, 340),
            (1331, 337),
            (1345, 330),
            (1353, 319),
            (1357, 302),
            (1358, 284),
            (1354, 258),
        ],
        3.2,
    )

    def ribbon(path, width, mat, axis=(1, 0, 0), depth=(0, 0, 3), sewn=False):
        axis = np.asarray(axis)
        rows = np.array(
            [
                [p + axis * k * width for k in (-0.5, 0, 0.5)]
                for p in np.array(path, float)
            ]
        )
        strip(rows, mat, depth)
        if sewn:
            for j in (-1, 1):
                tube(
                    rows[:, 1] + j * axis * (width / 2 - 2) + np.array(depth) * 0.12,
                    0.55,
                    TAN,
                    4,
                )

    def clasp(origin, across, along, w, h):
        a, b = np.array(across), np.array(along)
        p = np.array(origin)
        frame = []
        for x, y, angle in [(1, 1, 0), (-1, 1, 90), (-1, -1, 180), (1, -1, 270)]:
            for t in np.linspace(angle, angle + 90, 5) * pi / 180:
                frame.append(
                    p + a * (x * (w - 3) + 3 * cos(t)) + b * (y * (h - 3) + 3 * sin(t))
                )
        tube(frame + [frame[0]], 2.1, STEEL, 9)
        tube([p - a * w, p + a * w], 1.7, STEEL)
        tube([p, p + b * (h + 1)], 1.35, STEEL)

    def at_height(y):
        return np.array(
            [
                [np.interp(y, col[:, 1], col[:, j]) for j in range(3)]
                for col in body.transpose(1, 0, 2)
            ]
        )

    for sign in (-1, 1):
        x = sign * 86
        # Shoulder suspension and carry tabs return over the crown.
        ribbon(
            [
                (x, 1390, 121),
                (x, 1490, 112),
                (x, 1554, 132),
                (x, 1559, 187),
                (x, 1549, 224),
            ],
            28,
            HIDE,
            sewn=True,
        )
        # Front pocket fasteners.
        ribbon(
            [
                (x, 1171, 319),
                (x, 1190, 324),
                (x, 1214, 329),
                (x, 1244, 335),
                (x, 1260, 344),
                (x, 1284, 345),
            ],
            17,
            HIDE,
            sewn=True,
        )
        clasp((x, 1224, 332), (1, 0, 0), (0, 1, 0.16), 12, 11)
        # Free ends bow out over the outside pocket.
        path = [
            (x + sign * 10, 1244 + sign * 13, 358),
            (x + sign * 6, 1264, 356),
            (x, 1295, 351),
            (x, 1332, 348),
            (x, 1351, 340),
            (x, 1372, 313),
            (x, 1393, 278),
            (x, 1417, 282),
            (x, 1438, 306),
            (x, 1461, 306 + 5 * sign),
            (x, 1482, 301 + 8 * sign),
        ]
        ribbon(path, 20, TAN, sewn=True)
        clasp((x, 1412, 287), (1, 0, 0), (0, 1, 0.12), 14, 13)
        clasp((x, 1454, 307), (1, 0, 0), (0, 1, 0), 14, 7)
        for a, b in itertools.pairwise(path):
            q = (np.array(a) + b) / 2
            tube([q, q + [0, 0, 1.4]], 1.9, HIDE)
            tube(
                [
                    q + [1.9 * cos(t), 1.9 * sin(t), 1.4]
                    for t in np.linspace(0, 2 * pi, 10)
                ],
                0.58,
                HIDE,
                5,
            )
        for y in (1202, 1360):
            # Follow the gathered side of the bag with a stiff strap bridging hollows.
            row = at_height(y)[40 + sign * np.arange(8, 33)]
            band = []
            for k, (xx, _, zz) in enumerate(row):
                delta = row[min(24, k + 1)] - row[max(k - 1, 0)]
                outward = sign * np.array([-delta[2], 0, delta[0]])
                outward /= np.linalg.norm(outward)
                band.append(
                    np.array([xx, y, zz]) + outward * (3 if k in (0, 24) else 10)
                )
            band = np.array(band)
            band[:, 0] += sign * 2
            for _ in range(2):
                band[1:-1] = 0.25 * band[:-2] + 0.5 * band[1:-1] + 0.25 * band[2:]
            ribbon(band[::-1], 19, HIDE, (0, sign, 0), (sign * 3, 0, 0))
            centre = band[12] + [sign * 5, 0, 0]
            clasp(centre, (0, 1, 0), (0, 0, 1), 13, 12)
            for dz in (-22, 24):
                pos = band[12 - (2 if dz > 0 else -2)] + [sign * 2, 0, 0]
                ribbon(
                    [pos + [0, -12, 0], pos + [0, 12, 0]],
                    8,
                    TAN,
                    (0, 0, -sign),
                    (sign * 4, 0, 0),
                )
    patch = []
    for y in np.linspace(1372, 1413, 8):
        section = at_height(y)[33:48]
        patch.append(
            [
                [x, y, np.interp(x, section[:, 0], section[:, 2]) + 3]
                for x in np.linspace(-36, 36, 13)
            ]
        )
    strip(patch, TAN)
    a = np.array(patch)
    for border in (a[0], a[-1], a[:, 0], a[:, -1]):
        tube(border, 0.88, HIDE)
    for border in (a[1], a[-2]):
        for p, q in itertools.pairwise(border):
            tube([p, p + 0.68 * (q - p)], 0.52, TAN, 4)
    tube(
        [
            (-54, 1549, 178),
            (-51, 1567, 179),
            (-46, 1579, 180),
            (-37, 1585, 181),
            (-23, 1588, 182),
            (20, 1588, 182),
            (35, 1585, 182),
            (44, 1579, 181),
            (51, 1567, 180),
            (54, 1549, 178),
        ],
        6,
        HIDE,
        10,
    )

    harness_start = len(points)

    # Curved front panel, woven webbing, and two load-bearing shoulder loops.
    def chest_z(x, y):
        return -181 + 36 * (x / 167) ** 2 + max(0, y - 1400) * 0.24

    rows = []
    for y in np.linspace(1172, 1482, 30):
        width = 167 - 37 * max(0, (y - 1350) / 132)
        row = []
        for k in np.linspace(1, -1, 37):
            x = k * width
            row.append(
                [
                    x,
                    y - 26 * k * k + 9 * abs(k) ** 4,
                    chest_z(x, y) + 2 * sin(y * 0.08 + x * 0.012),
                ]
            )
        rows.append(row)
    strip(rows, CANVAS, (0, 0, -6))
    for row in (rows[-1], rows[0]):
        tube(row, 3, HIDE)
    for side in (0, -1):
        tube(np.array(rows)[:, side], 2, HIDE)
    for y in (1330, 1365, 1400):
        panel = []
        for dy in (-11, -9, 9, 11):
            panel.append(
                [
                    [
                        x,
                        y + dy - 7 * (x / 140) ** 2,
                        chest_z(x, y) - 4 - 2.5 * sin(x * pi / 33) ** 2,
                    ]
                    for x in np.linspace(141, -141, 49)
                ]
            )
        strip(panel, CANVAS, (0, 0, -3))
        tube(panel[0], 0.82, HIDE, 5)
    for sign in (-1, 1):
        path = [
            [sign * x, y, z]
            for x, y, z in [
                (120, 1290, -169),
                (127, 1390, -173),
                (133, 1460, -158),
                (135, 1510, -117),
                (140, 1555, -69),
                (146, 1591, -21),
                (150, 1598, 23),
                (147, 1592, 76),
                (136, 1574, 114),
                (117, 1520, 154),
                (103, 1450, 170),
            ]
        ]
        # Follow the strap normal round the shoulder instead of extruding along world Z.
        path = np.array(path, float)
        d = np.gradient(path, axis=0)
        normal = np.cross(d, [-1, 0, 0])
        normal = -normal / np.linalg.norm(normal, axis=1)[:, None]
        bands = []
        for r in [0, 5, 10]:
            bands.append(
                np.array(
                    [
                        [
                            p + [x, 0, 0] + n * (r + 2 * (1 - (x / 25) ** 2))
                            for x in np.linspace(25, -25, 7)
                        ]
                        for p, n in zip(path, normal)
                    ]
                )
            )
        grid(bands[0], HIDE, True)
        grid(bands[-1], CANVAS)
        for col in (0, -1):
            grid(np.stack([q[:, col] for q in bands], 1), HIDE, col == 0)
            tube(bands[-1][:, col], 1.7, HIDE)
        for col in (1, -2):
            tube(bands[-1][:, col] + normal, 0.75, TAN, 5)
        clasp(path[2] + normal[2] * 14, (1, 0, 0), (0, 1, 0.5), 23, 13)
    # Small folded chest pocket. A raised flap casts a narrow shadow on the pouch.
    for y0, y1, z in [(1350, 1442, -204), (1394, 1444, -214)]:
        panel = []
        for t in np.linspace(0, 1, 12):
            panel.append(
                [
                    [
                        x,
                        y0 + (y1 - y0) * t - 5 * (1 - (x / 64) ** 2),
                        z + 9 * (x / 64) ** 4 + 9 * t**6 + 1.5 * sin(x * 0.16 + t),
                    ]
                    for x in np.linspace(64, -64, 24)
                ]
            )
        strip(panel, CANVAS, (0, 0, -16))
        tube(panel[0], 1.4, HIDE)
        for edge in (0, -1):
            tube(np.array(panel)[:, edge], 1.5, CANVAS)
    ribbon(
        [[0, 1378, -209], [0, 1401, -217], [0, 1428, -216]],
        17,
        HIDE,
        (-1, 0, 0),
        (0, 0, -4),
        True,
    )
    clasp((0, 1391, -218), (1, 0, 0), (0, 1, -0.22), 10, 7)

    p = np.array(points) * 0.001
    t = np.array(faces)
    a, b, c = p[t].transpose(1, 0, 2)
    fn = np.cross(b - a, c - a)
    assert np.all(np.linalg.norm(fn, axis=1) > 1e-14)
    n = np.zeros_like(p)
    for j in range(3):
        np.add.at(n, t[:, j], fn)

    def unit(v):
        return v / np.linalg.norm(v, axis=1)[:, None]

    n = unit(n)
    tangent = unit(np.cross(n, np.eye(3)[abs(n).argmin(1)]))
    v = np.c_[
        np.zeros(len(p)),
        p,
        n,
        tangent,
        np.cross(n, tangent),
        np.zeros(len(p)),
        np.array(uvs) + [36, 0],
    ].astype("<f4")
    v.view("<u2")[:, :2] = 10
    assert np.isfinite(v).all()
    return v, t, harness_start
