"""Check the two-sided millimetre pane contract outside of the game."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np

from hd_pane import bake
from refuge_rt import chunks


class PaneTests(unittest.TestCase):
    def test_approved_meshes(self):
        root = Path(__file__).parent
        recipe = json.loads((root / "house/panes.json").read_text())
        models = json.loads((root / "house_bundle.json").read_text(encoding="utf8"))["models"]
        for name, cells in recipe["windows"].items():
            data = bake(cells, recipe["texture"])
            self.assertEqual(hashlib.sha256(data).hexdigest(), models["cordon_hd\\" + name]["sha256"])
            parts = dict(chunks(data))
            v = np.frombuffer(parts[3], "<f4", offset=8).reshape(-1, 8)
            solid = v[v[:, 6] < .94]
            self.assertAlmostEqual(np.ptp(solid[:, 2]), .0027)
            self.assertEqual(set(solid[:, 5]), {-1., 1.})
            self.assertTrue((v[:, 6] > .94).any())
            self.assertTrue((solid[:, 6:] >= 0).all())

    def test_bad_shards(self):
        for side, a, b, reach in [("B", .1, .7, .5), ("T", .6, .3, .15)]:
            with self.assertRaises(ValueError):
                bake([[0., 0., 1., 1., [[side, a, b, reach, "tip"]]]], "test")
