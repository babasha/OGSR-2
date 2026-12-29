import unittest
import struct
import zlib
import numpy as np
from screen_lods import encode, locks, worth_saving


class ScreenLevels(unittest.TestCase):
    def setUp(self):
        xyz=np.array([[0,0,0],[1,0,0],[0,1,0],[1,1,0]],'f4')
        self.part=(xyz,None,np.array([0,1,2,1,3,2],'u4'))

    def test_minimum_saving(self):
        for prev,cur in [(1566,1544),(1134,1092),(1134,1084),(1296,1287),(252,250)]:
            self.assertFalse(worth_saving(prev,cur,.25))
        self.assertTrue(worth_saving(800,600,.25))
        self.assertFalse(worth_saving(800,601,.25))
        self.assertTrue(worth_saving(800,601,.20))
        with self.assertRaises(ValueError):
            worth_saving(800,10,-1)

    def test_format(self):
        result=encode(b'm',[self.part],[[np.arange(3)]],[80,8])
        self.assertEqual(struct.unpack_from('<4sIII',result),(b'HDI1',zlib.crc32(b'm'),1,2))
        self.assertEqual(struct.unpack_from('<I',result,len(result)-4)[0],zlib.crc32(result[:-4]))

    def test_invalid(self):
        with self.assertRaises(ValueError):
            encode(b'm',[self.part],[[np.array([0,1,4])]], [80,8])
        with self.assertRaises(ValueError):
            encode(b'm',[self.part],[[np.arange(3)]],[8,80])

    def test_boundaries(self):
        self.assertTrue(locks([self.part,self.part])[1].all())
        self.assertTrue(locks([self.part])[0][:2].all())
