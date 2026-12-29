"""Rigid OGF at rest -> static OGF for level.hddecor, scaled about its origin.

python static_copy.py <source.ogf> <output.ogf> [scale] [x,y,z,pitch,yaw,roll ...]
One copy per pose, in the metres and degrees of level.hddecor. UVs, materials
and triangle order are kept.
"""
import struct, sys
import numpy as np


def chunks(data):
    at = 0
    while at < len(data):
        kind, size = struct.unpack_from("<II", data, at)
        yield kind & 0x7FFFFFFF, data[at + 8:at + 8 + size]  # some packs set the high bit on plain data
        at += 8 + size


def pack(kind, data):
    return struct.pack("<II", kind, len(data)) + data


def head(kind, pos):
    low, high = pos.min(0), pos.max(0)
    centre = (low + high) / 2
    radius = np.linalg.norm(pos - centre, axis=1).max()
    return pack(1, struct.pack("<BBH10f", 4, kind, 0, *low, *high, *centre, radius))


def turn(rows, angles):
    """Rotation of a level.hddecor row: roll, then pitch, then yaw."""
    rows = rows.astype("f8")
    for axis in (2, 0, 1):
        a, b = (axis + 1) % 3, (axis + 2) % 3
        c, s = np.cos(np.radians(angles[axis])), np.sin(np.radians(angles[axis]))
        rows[:, a], rows[:, b] = rows[:, a] * c - rows[:, b] * s, rows[:, a] * s + rows[:, b] * c
    return rows


def main(source, output, scale=1.0, poses=((0.0,) * 6,)):
    root = dict(chunks(open(source, "rb").read()))
    assert root[1][1] == 10, "expected a rigid skeleton"
    parts, points = [], []
    for n, (_, child) in enumerate(chunks(root[9])):
        leaf = dict(chunks(child))
        assert leaf[1][1] == 5 and 6 not in leaf, "expected a plain rigid part"
        layout, count = struct.unpack_from("<II", leaf[3])
        rows = np.frombuffer(leaf[3], "<f4", offset=8).reshape(count, 15)  # XYZ N T B UV bone
        assert layout == 1 or layout == 0x12071980, "expected one bone per vertex"
        copies = [np.concatenate((turn(rows[:, :3] * scale, pose[3:]) + pose[:3], turn(rows[:, 3:6], pose[3:]),
                                  rows[:, 12:14]), axis=1) for pose in poses]
        body = np.concatenate(copies).astype("<f4")
        order = np.frombuffer(leaf[4], "<u2", offset=4).astype("<u4")
        order = np.concatenate([order + k * count for k in range(len(poses))])
        assert len(body) <= 65536, "too many vertices for one part"
        pos = body[:, :3]
        points.append(pos)
        parts.append(pack(n, head(0, pos) + pack(2, leaf[2]) +
                          pack(3, struct.pack("<II", 0x112, len(body)) + body.tobytes()) +
                          pack(4, struct.pack("<I", len(order)) + order.astype("<u2").tobytes())))
    open(output, "wb").write(head(1, np.concatenate(points)) + pack(9, b"".join(parts)))


if __name__ == "__main__":
    places = [tuple(map(float, text.split(","))) for text in sys.argv[4:]]
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 1.0, places or ((0.0,) * 6,))
