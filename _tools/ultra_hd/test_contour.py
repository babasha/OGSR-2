import unittest
import numpy as np
from check_contour import gaps


class TestContour(unittest.TestCase):
    def test_split_joint(self):
        a, b, c = (0.,0.,0.), (.05,.03,.04), (.10,.06,.08)
        self.assertFalse(list(gaps([(a,c)], np.array([[c,b],[a,b]]), .00008)))

    def test_shortfall(self):
        a, b = (0.,0.,0.), (1.,0.,0.)
        for pieces in [[[a,(.67,0.,0.)],[(.6703,0.,0.),b]],
                       [[a,(1.,0.,.018)]]]:
            self.assertEqual(len(list(gaps([(a,b)], np.array(pieces), .00008))), 1)
