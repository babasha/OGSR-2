import unittest
import numpy as np
from grain import validate_grain


class GrainTest(unittest.TestCase):
    def setUp(self):
        self.board=np.zeros((4,14))
        self.board[:,:3]=[[0,0,0],[2,0,0],[2,.1,0],[0,.1,0]]
        self.board[:,12:]=self.board[:,:2]

    def faces(self):
        return self.board[[[0,1,2],[0,2,3]]]

    def test_reverse_is_longitudinal(self):
        self.board[:,12]*=-1
        self.assertEqual(validate_grain(self.faces(),"u","bench"),2)

    def test_one_bad_board_in_rotated_pair(self):
        first=self.faces()
        self.board[:,:2]=self.board[:,[1,0]]+4
        pair=np.concatenate((first,self.faces()))
        self.assertEqual(validate_grain(pair,"u","pair"),4)
        pair[2:,:,12:]=pair[2:,:,12:][:,:,::-1]
        with self.assertRaisesRegex(ValueError,"cross-grain triangles 2/4"):
            validate_grain(pair,"u","pair")

    def test_invalid_direction(self):
        with self.assertRaisesRegex(ValueError,"grain must"):
            validate_grain(self.faces(),"x","board")
