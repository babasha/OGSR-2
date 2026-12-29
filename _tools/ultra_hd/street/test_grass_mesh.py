import struct
import unittest
import zlib

import numpy as np

import grass_mesh as gm


def chunk(key, data):
    return struct.pack('<II', key, len(data))+data


def source(origin=(0,0)):
    vertices = np.zeros((24,5), '<f4')
    vertices[:, 1] = np.arange(24)
    model = (b'detail\0tuft_species_0\0'+struct.pack('<IffII', 0x48440000, .5, 1., 24, 84)
             +vertices.tobytes()+gm.BLADE.astype('<u2').tobytes())
    field = np.zeros((16,16,8), 'u1')
    field[0,0,0] = 255
    return chunk(1, chunk(0, model))+chunk(0x5848, struct.pack('<4i',*origin,2,2)+field.tobytes())


class MeshTest(unittest.TestCase):
    def test_packet_layout(self):
        raw = source()
        data = gm.pack(raw,(0,0,4,4))
        packet = dict(gm.chunks(data))[0x4733]
        self.assertEqual(len(packet)%16, 0)
        self.assertEqual(data[:len(raw)], raw)
        magic, models, habitat, checksum, off, count = struct.unpack_from('<6I', packet)
        self.assertEqual((magic,off,count), (0x31534d47,132,1))
        self.assertEqual(checksum, zlib.crc32(packet[528:]))
        self.assertEqual(struct.unpack_from('<4I',packet,off*4), (4,148,24,0))
        self.assertEqual(data, gm.pack(raw,(0,0,4,4)))
        with self.assertRaisesRegex(ValueError,'original'):
            gm.pack(data,(0,0,4,4))

    def test_outside(self):
        with self.assertRaisesRegex(ValueError,'outside'):
            gm.pack(source((-2,0)),(0,0,4,4))

    def test_mixed_topology(self):
        faces = np.vstack((gm.BLADE, gm.BLADE+24, np.arange(300).reshape(-1,3)+48))
        decoded = []
        for verts, local in gm.split(faces, True):
            idx = gm.BLADE if local is None else np.asarray(local)
            self.assertLessEqual(len(verts),32)
            self.assertLessEqual(len(idx),32)
            decoded.extend(verts[idx])
        np.testing.assert_array_equal(faces,decoded)

    def test_cut_inside_blade(self):
        damaged = gm.BLADE.copy()
        damaged[26, 0] = 1
        blocks = list(gm.split(damaged, True))
        self.assertEqual(len(blocks), 1)
        ids, local = blocks[0]
        self.assertIsNotNone(local)
        np.testing.assert_array_equal(ids[local], damaged)

    def test_no_ribbon_for_broad_leaf(self):
        _, local = next(gm.split(gm.BLADE, False))
        self.assertIsNotNone(local)
