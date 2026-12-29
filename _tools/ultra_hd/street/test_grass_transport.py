import ctypes
import os
import unittest

import numpy as np

from grass_transport import candidates, choose, assemble


class RootTest(unittest.TestCase):
    def test_negative_slot(self):
        roots = list(candidates(-102, -71))
        self.assertEqual(len(roots), 121)
        self.assertEqual(roots, list(candidates(-102, -71)))
        self.assertEqual(len(set(k for k, x, z in roots)), 121)
        for k, x, z in roots:
            self.assertIsNone(choose(np.zeros(8, 'u1'), k))
            self.assertEqual(choose(np.array([0, 255, 0, 0, 0, 47, 0, 0], 'u1'), k), 47)

    def test_bad_cache(self):
        import struct
        with self.assertRaisesRegex(ValueError, 'heightmap'):
            assemble({0: struct.pack('<6I', 3, 1, 0, 0, 4, 4)}, np.zeros((8, 7)), (0, 0, 4, 4))


@unittest.skipUnless(os.getenv('GRASS_KERNEL'), 'set GRASS_KERNEL to the compiled CPU baker')
class TransportTest(unittest.TestCase):
    def test_cutout_and_direct_range(self):
        fn = ctypes.CDLL(os.environ['GRASS_KERNEL']).transport
        fn.argtypes = [ctypes.c_int, ctypes.c_int] + [ctypes.c_void_p]*5
        v = np.zeros((5, 6), 'f')
        v[1:, :3] = [[-.1,.085,-.1], [.1,.085,-.1], [.1,.085,.1], [-.1,.085,.1]]
        f = np.array([[1,2,3], [3,4,1]], 'i')
        alpha = np.zeros((2048,2048), 'u1')
        sun = np.array([0,1,0], 'f')
        out = np.zeros((5,4), 'u1')

        def bake():
            self.assertEqual(fn(5,2,*(a.ctypes.data for a in (v,f,alpha,sun,out))), 0)
            return out[0].tolist()

        self.assertEqual(bake(), [255]*4)
        alpha.fill(255)
        blocked = bake()
        self.assertEqual(blocked[3], 0)
        self.assertLess(blocked[1], 220)
        self.assertLess(blocked[2], 255)
        v[1:,1] = .24
        self.assertEqual(bake()[1::2], [255,255])
