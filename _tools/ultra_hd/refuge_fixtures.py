"""Prepare disposable l01_escape fixtures for the static floor A/B/C run.

Run in the repo root. The inputs are read-only. Output must be a new directory.
"""
import argparse
import math
from pathlib import Path
import struct

from level_geometry import chunks, pools


def pack(parts):
    return b"".join(struct.pack("<II", key, len(value)) + value for key, value in parts)


def boards(root, child):
    """Re-export the legacy overlay as a closed replacement, in local space."""
    part = dict(chunks(child))
    fmt, count = struct.unpack_from("<II", part[3])
    record = struct.Struct("<14fI")
    rows = [list(x) for x in record.iter_unpack(part[3][8:])]
    indices = list(struct.unpack("<1008H", part[4][4:]))
    if count != 672 or len(rows) != count or fmt != 302455168:
        raise ValueError("Expected the original 56 bevelled strips (1W)")
    for i in range(0, count, 12):
        short = rows[i][0] > 1.027
        for j, v in enumerate(rows[i:i + 12]):
            v[0] += -.001 if j in (0, 3) else .001 if j in (9, 10) else 0
            v[2] += .001 if j % 4 < 2 else -.001
            if abs(v[2] - (-1.049 if short else -2.069)) < .0001:
                v[2] = -1.052 if short else -2.072
        # Widening the bevel changes its slope. Keeping the narrower
        # source normal can reverse the view-facing test at grazing angles.
        for start in (i, i+8):
            a, b = rows[start:start+2]
            dx, dy = b[0]-a[0], b[1]-a[1]
            length = math.hypot(dx, dy)
            for v in rows[start:start+4]:
                v[3:9] = [-dy/length, dx/length, 0., dx/length, dy/length, 0.]
    # Snap the outer edge to the donor after float32 translation.
    stove_edge = -131.4499969482422 - struct.unpack("<f", struct.pack("<f", -130.378))[0]
    for left, right, near, far in [(-1.488, -.188, -2.072, -2.112), (2.047, 2.952, -1.052, stove_edge)]:
        # The threshold and stove rebates meet the donor at the original
        # floor height. Their inner edges must follow the bevels, not run
        # 2..8 mm below the open ends of the planks. Clip at the jambs.
        for i in range(0, count, 4):
            a, b = rows[i+3], rows[i+2]
            if abs(a[2]-near) > 1e-6 or abs(b[2]-near) > 1e-6:
                continue
            x0, x1 = max(left, a[0]), min(right, b[0])
            if x1-x0 < 1e-7:
                continue
            start = len(rows)
            for j, x in enumerate((x0, x1, x1, x0)):
                v = a.copy()
                f = (x-a[0])/(b[0]-a[0])
                top = a[1]+f*(b[1]-a[1])
                slope = (top+1.1187)/(near-far)
                scale = math.hypot(1, slope)
                v[:3] = [x, top if j < 2 else -1.1187, near if j < 2 else far]
                v[3:12] = [0., 1/scale, -slope/scale, 1., 0., 0., 0., slope/scale, 1/scale]
                v[12] = a[12]+f*(b[12]-a[12])
                v[13] = a[13] + (v[2]-near)*(rows[i][13]-a[13])/(rows[i][2]-near)
                rows.append(v)
            indices.extend(start + j for j in (0, 1, 2, 0, 2, 3))
    part[3] = struct.pack("<II", fmt, len(rows)) + b"".join(record.pack(*x) for x in rows)
    part[4] = struct.pack(f"<I{len(indices)}H", len(indices), *indices)
    lo = [min(col) for col in list(zip(*rows))[:3]]
    hi = [max(col) for col in list(zip(*rows))[:3]]
    mid = [(x + y) / 2 for x, y in zip(lo, hi)]
    radius = sum((x - y)**2 for x, y in zip(mid, lo))**.5
    for node in (part, root):
        node[1] = node[1][:4] + struct.pack("<10f", *lo, *hi, *mid, radius)
    root[9] = pack([(0, pack(part.items()))])
    return pack(root.items())



def donor(level):
    import configparser
    config = configparser.ConfigParser()
    config.read(Path(__file__).with_name("refuge-static.hddecor"))
    target = next(s for s in config.values() if s.get("mode") == "REPLACE")
    bounds = [float(v) for key in ("target_min", "target_max") for v in target[key].split(",")]
    parts = dict(chunks(memoryview((level / "level").read_bytes())))
    shaders = bytes(parts[2][4:]).decode("cp1251", errors="replace").split("\0")
    geom = dict(chunks(memoryview((level / "level.geom").read_bytes())))
    vertices, indices = pools(geom[9], True), pools(geom[10], False)
    matches = []
    for _, visual in chunks(parts[3]):
        data = dict(chunks(visual))
        if 21 not in data or data[1][1] != 0:
            continue
        shader = shaders[struct.unpack_from("<H", data[1], 2)[0]].partition("/")[2].split(",")
        if shader[0] != target["target_texture"] or target["target_lightmap"] not in shader:
            continue
        vb, base, count, ib, first, length = struct.unpack("<6I", data[21])
        stride, verts = vertices[vb]
        if stride != 32:
            continue
        verts = verts[base * stride:(base + count) * stride]
        xyz = list(zip(*struct.iter_unpack("<3f20x", verts)))
        actual = [fn(col) for fn in (min, max) for col in xyz]
        if all(abs(x - y) <= float(target["tolerance"]) for x, y in zip(actual, bounds)):
            matches.append(bytes(verts) + bytes(indices[ib][1][first * 2:(first + length) * 2]))
    if len(matches) != 1:
        raise ValueError(f"Expected one reference donor, found {len(matches)}")
    return matches[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gamedata", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    level = args.gamedata / "levels/l01_escape"
    original = (level / "level.decor").read_bytes()
    if original.count(b"refuge_planks") != 1:
        raise ValueError("Expected exactly one legacy placement")
    model = (args.gamedata / "meshes/cordon_hd/refuge_planks.ogf").read_bytes()
    root = dict(chunks(model))
    children = dict(chunks(root[9]))
    if list(children) != [0, 1, 2] or not dict(chunks(children[0]))[2].startswith(b"cordon_hd\\porch_floor\0"):
        raise ValueError("Unexpected refuge_planks parts")
    # Preserve both window parts in the stock control, without the floor.
    root[9] = pack([(0, children[1]), (1, children[2])])
    data = donor(level)
    out = args.output
    out.mkdir(parents=True)
    (out / "refuge_boards.ogf").write_bytes(boards(root.copy(), children[0]))
    (out / "donor.bin").write_bytes(data)
    (out / "refuge_trim.ogf").write_bytes(pack(root.items()))
    (out / "stock.decor").write_bytes(original.replace(b"refuge_planks", b"refuge_trim"))
    (out / "hd.decor").write_bytes(original)
    (out / "static.decor").write_bytes(
        b"".join(row for row in original.splitlines(True) if b"refuge_planks" not in row)
    )
    (out / "refuge-static.hddecor").write_bytes(Path(__file__).with_name("refuge-static.hddecor").read_bytes())


if __name__ == "__main__":
    main()
