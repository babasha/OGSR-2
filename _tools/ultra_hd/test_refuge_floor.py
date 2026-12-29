"""Check actual exported seams at both cutouts, including plank bevels."""
import struct
import unittest
from pathlib import Path

from refuge_fixtures import boards, chunks


class FloorSeams(unittest.TestCase):
    def test_closed_rebates(self):
        meshes = (Path(__file__).resolve().parents[2] /
                  "mod_overrides/gunslinger/gamedata/meshes/cordon_hd")
        root = dict(chunks((meshes / "refuge_planks.ogf").read_bytes()))
        model = boards(root, dict(chunks(root[9]))[0])
        self.assertEqual(model, (meshes / "refuge_boards.ogf").read_bytes())
        part = dict(chunks(dict(chunks(dict(chunks(model))[9]))[0]))
        rows = list(struct.iter_unpack("<14fI", part[3][8:]))
        for z, left, right in [(-2.072, -1.488, -.188), (-1.052, 2.047, 2.952)]:
            strips = [(rows[i+3], rows[i+2]) for i in range(0, 672, 4)
                      if abs(rows[i+3][2]-z) < 1e-6]
            previous = left
            for i in range(672, len(rows), 4):
                a, b, c, d = rows[i:i+4]
                if abs(a[2]-z) > 1e-6:
                    continue
                self.assertAlmostEqual(a[0], previous, delta=1e-6)
                self.assertGreater(b[0], a[0])
                previous = b[0]
                for v in (c, d):
                    self.assertAlmostEqual(v[1], -1.1187, delta=1e-6)
                # Both ends on the same strip imply continuity along the edge.
                lo, hi = next((p, q) for p, q in strips
                              if p[0]-1e-6 <= a[0] and b[0] <= q[0]+1e-6)
                for v in (a, b):
                    t = (v[0]-lo[0])/(hi[0]-lo[0])
                    self.assertAlmostEqual(v[1], lo[1]+t*(hi[1]-lo[1]), delta=1e-6)
                    self.assertEqual(v[2], lo[2])
            self.assertAlmostEqual(previous, right, delta=1e-6)
