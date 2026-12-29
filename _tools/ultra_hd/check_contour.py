"""Audit exposed boundaries in HD mask batches against the retained donor.
All points in world metres. Test each boundary as a continuous interval,
including when one donor segment corresponds to many inserted segments.
"""
import argparse
import collections
import json
import struct
from pathlib import Path

import numpy as np
from insert_geometry import V


def batches(data):
    def get(pos):
        return struct.unpack_from('<I', data, pos)[0]
    offset = 12
    for _ in range(get(4)):
        offset += 20 + 4 * get(offset + 16)
        count = get(offset)
        offset += 4
        for _ in range(count):
            length = get(offset)
            offset += 4
            key = data[offset:offset+length].decode().replace(chr(92), '/')
            offset += length
            nv, ni = get(offset), get(offset + 4)
            offset += 8
            points = np.ndarray((nv, 3), '<f4', data, offset, (V.size, 4))
            offset += V.size * nv
            indices = np.frombuffer(data, '<u2', ni, offset).reshape(-1, 3)
            offset += 2 * ni
            yield key, points[indices].astype(float)


def contour(triangles):
    counts = collections.Counter(tuple(sorted((tuple(a), tuple(b))))
                                 for tri in triangles
                                 for a, b in zip(tri, tri[[1, 2, 0]]))
    return np.asarray([e for e, n in counts.items() if n == 1], float).reshape(-1, 2, 3)


def gaps(required, candidate, tolerance):
    """Find breaks in collinear edge chains within the given tolerance."""
    for a, b in np.asarray(required, float):
        length = np.linalg.norm(b-a)
        if length <= tolerance:
            continue
        unit = (b-a) / length
        delta = candidate - a
        projection = delta @ unit
        error = np.linalg.norm(delta - projection[:, :, None]*unit, axis=2)
        spans = np.sort(projection[np.max(error, axis=1) <= tolerance], axis=1)
        end = 0.
        for lo, hi in spans[np.argsort(spans[:, 0])]:
            if lo > end + tolerance:
                break
            end = max(end, hi)
        if end < length - tolerance:
            yield [*map(float, a + end*unit), *map(float, b)]


def check(mask, recipe):
    source = collections.defaultdict(list)
    for key, triangles in batches(mask.read_bytes()):
        source[key].append(triangles)
    parts = [np.concatenate(source[k]) for k in recipe['batches']]
    if not recipe['edges'] or not 0 < recipe['tolerance_m'] <= 0.001:
        raise ValueError('contour requires donor edges and tolerance in (0, 1] mm')
    candidates = contour(np.concatenate(parts))
    return list(gaps(np.asarray(recipe['edges'], float), candidates, recipe['tolerance_m']))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mask', type=Path)
    parser.add_argument('recipe', type=Path)
    args = parser.parse_args()
    broken = check(args.mask, json.loads(args.recipe.read_text(encoding='utf-8')))
    print(json.dumps(dict(broken=len(broken), segments=broken)))
    raise SystemExit(bool(broken))
