import unittest

import numpy as np

from check_facade import grid, steps


class FacadeTest(unittest.TestCase):
    def test_stepped_highlights(self):
        y, x = np.indices((43, 670))
        a = np.full(x.shape, 38, dtype=np.float32)
        self.assertEqual(steps(a), 0)
        a[(y > 15 + (x//30) % 3 * 5) & (y < 33)] += 20
        self.assertGreater(steps(a), .08)

    def test_tiles_not_stripes(self):
        y, x = np.indices((60, 450))
        a = np.float32(38 + 6*((x//10) % 2))
        self.assertEqual(grid(a), 0)
        self.assertGreater(grid(np.float32(38 + 6*((x//10 + y//10) % 2))), .04)

    def test_reserve_from_triangles(self):
        import struct
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from build_hd import validate_patch_shapes

        with TemporaryDirectory() as folder:
            library = Path(folder) / 'library.txt'
            library.write_text('', encoding='utf8')
            header = b'HDM2' + struct.pack('<II', 1, 0) + bytes(20)
            batch = struct.pack('<II', 1, 1) + b'x' + struct.pack('<II', 3, 3)
            data = header + batch + bytes(96 + 6 + 8)
            self.assertEqual(validate_patch_shapes(data, library), len(data) + 264 + 4096)
            with self.assertRaises(ValueError):
                validate_patch_shapes(data[:-1], library)
