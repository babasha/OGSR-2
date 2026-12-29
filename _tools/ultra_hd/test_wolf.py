"""Structural checks for the exported Wolf model, without launching the game."""

import struct
import unittest
from pathlib import Path

import numpy as np
from mesh import chunks
from PIL import Image

DATA = Path(__file__).resolve().parents[2] / "mod_overrides/gunslinger/gamedata"


class WolfExport(unittest.TestCase):
    def test_wolf(self):
        model = dict(chunks((DATA / "meshes/actors/unic/npc_wolf.ogf").read_bytes()))
        leaves = dict(chunks(model[9]))
        self.assertEqual(list(leaves), list(range(5)))
        n = struct.unpack_from("<I", model[13])[0]
        self.assertEqual(n, 45)
        bounds = np.frombuffer(model[1], "<f4", 6, 4).reshape(2, 3)
        for i, leaf in leaves.items():
            m = dict(chunks(leaf))
            kind, count = struct.unpack_from("<II", m[3])
            two = kind == 0x240E3300
            self.assertEqual(two, i != 4)
            a = np.frombuffer(m[3], "<f4", offset=8).reshape(count, 16 if two else 15)
            self.assertTrue(np.isfinite(a).all())
            pos = a[:, 1:4] if two else a[:, :3]
            self.assertTrue(
                ((pos >= bounds[0] - 1e-5) & (pos <= bounds[1] + 1e-5)).all()
            )
            ids = a.view("<u2")[:, :2] if two else a.view("<u4")[:, 14:]
            self.assertLess(ids.max(), n)
            self.assertEqual(bool((ids == 11).any()), i == 3)
            if two:
                self.assertTrue(((a[:, 13] >= -1e-5) & (a[:, 13] <= 1.00001)).all())
            indices = np.frombuffer(m[4], "<u2", offset=4)
            self.assertEqual(len(indices), struct.unpack_from("<I", m[4])[0])
            if 6 in m:
                offset, faces, _ = struct.unpack_from("<IHH", m[6], 20)
                indices = indices[offset : offset + 3 * faces]
            self.assertLess(indices.max(), count)
            self.assertLess(len(indices) // 3, 65536)
            self.assertEqual(len(indices) % 3, 0)
            name = m[2].split(b"\0")[0].decode().replace(chr(92), "/")
            base = DATA / "textures" / name
            meta = dict(chunks(base.with_suffix(".thm").read_bytes()))
            bump = meta[2071][8:-1].decode().replace(chr(92), "/")
            self.assertEqual(bump, name + "_bump")
            for tex in [name, bump]:
                with Image.open(DATA / "textures" / (tex + ".dds")) as img:
                    self.assertEqual(
                        img.size, struct.unpack_from("<II", meta[2066], 24)
                    )


if __name__ == "__main__":
    unittest.main()
