import unittest

import numpy as np

from bedding import clearance, smooth


class FabricTests(unittest.TestCase):
    def test_separation(self):
        base = np.array([[[0., 0, 0], [0, 0, 1], [1, 0, 0]]])
        # Last two have no horizontal overlap. One overlaps in AABB only.
        other = np.concatenate([base + [0, .025, 0], base - [0, .01, 0],
                                base + [.7, 0, .7], base + [2, 0, 0]])
        idx, amount = clearance(base, other)
        np.testing.assert_array_equal(idx, [0, 1])
        np.testing.assert_allclose(amount, [-.025, .01])

    def test_seam(self):
        p = np.zeros((9, 15))
        p[:, :3] = [[0, 0, 0], [0, 0, 1], [1, 0, 0],
                    [1, 0, 0], [0, 0, 1], [1, .1, 1],
                    [0, 0, 0], [1, 0, 0], [1, -.1, 0]]
        p[:, 6] = 1
        smooth(p, np.arange(9).reshape(3, 3))
        np.testing.assert_allclose(p[2, 3:6], p[3, 3:6])
        self.assertAlmostEqual(p[0, 3:6] @ p[6, 3:6], 0)
        for v in p:
            frame = v[3:12].reshape(3, 3)
            np.testing.assert_allclose(frame @ frame.T, np.eye(3), atol=1e-6)


if __name__ == '__main__':
    unittest.main()
