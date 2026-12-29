"""Offline checks. Run with python -m unittest discover -s _tools/ultra_hd -p test_relief.py."""
import tempfile
import unittest
from pathlib import Path
import numpy as np

from insert_geometry import ogf
from relief_maps import auxiliary, combine, dds, SCALE
from relief_trial import surface, control_mesh, trial_sections


class MaterialScope(unittest.TestCase):
    def test_neighbouring_masks_do_not_inherit_test_texture(self):
        manifest = '[far]\nmode = REPLACE\nmask = donor\n[chair]\nmode = ADD\n'
        self.assertEqual(list(trial_sections(manifest)), ['[chair]\nmode = ADD\n'])


class SignedRelief(unittest.TestCase):
    def test_height_encoding(self):
        with tempfile.TemporaryDirectory() as d:
            h=np.zeros((32,32))
            h[:,8:16]=-.011
            h[:,16:24]=.004
            decoded={}
            for kind in ('bc3','bc4','r16'):
                path=Path(d)/kind
                decoded[kind]=dds(path,h,kind)
                self.assertEqual(decoded[kind][0,0],0)
                np.testing.assert_allclose(decoded[kind],h,atol=.00008)
            np.testing.assert_array_equal(decoded['bc3'],decoded['bc4'])
            self.assertEqual((Path(d)/'bc3').stat().st_size-148,2*((Path(d)/'bc4').stat().st_size-148))

    def test_pin_last(self):
        base=np.array([.005,.002])
        delta=np.array([-.01,-.002])
        np.testing.assert_allclose(combine(base,delta,np.array([1.,0.])),[-.005,0])
        with self.assertRaises(ValueError):
            combine(base,base+SCALE,np.ones_like(base))

    def test_insert(self):
        x=dict(size=[1,1],uv=[.5,.5],contacts=[[0,0,.1]],source='stone')
        pts=np.concatenate([face for _,face in ogf(surface(x,np.full((32,32),.01),.05))])
        self.assertTrue(np.all(pts[np.max(abs(pts[:,:2]),1)==.5,2]==0))
        self.assertTrue(np.all(pts[np.linalg.norm(pts[:,:2],axis=1)<.1,2]==0))
        self.assertAlmostEqual(pts[:,2].max(),.01)

    def test_displace_once(self):
        item=dict(size=[.64,.64],uv=[.5,.5],source='stone')
        h=np.full((32,32),-.008)
        for variant in 'ABD':
            mesh=control_mesh(item,h,variant,.01,h*.25)
            verts=np.concatenate([face for _,face in ogf(mesh)])
            self.assertAlmostEqual(verts[:,2].min(),-.01 if variant=='D' else 0.)

    def test_packed_displacement_directions(self):
        from insert_geometry import chart, split, V
        item=dict(size=[.64,.64],uv=[.5,.5],source='stone',ogf='patch.ogf',
                  origin=[0,0,0],right=[1,0,0],normal=[0,1,0])
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            (root/item['ogf']).write_bytes(control_mesh(item,np.zeros((32,32)),'B',.01))
            cage=chart(item,root)
            donor=np.zeros((3,19))
            donor[:,:3]=[[-1,0,-1],[0,2e-6,1],[1,0,-1]]
            normals=set()
            for k,_,verts,_ in split(donor,[cage],{},planar={0}):
                if k==0:
                    normals.update(V.unpack(v)[3:6] for v in verts)
            self.assertEqual(normals,{(128,255,128)})

    def test_cavity(self):
        h=np.zeros((256,256))
        h[:,80:82]=-.01
        n,ao=auxiliary(h)
        self.assertLess(ao[0,80],ao[0,5])
        self.assertGreater(n[0,79,0],0)
        self.assertLess(n[0,82,0],0)
        np.testing.assert_allclose(np.linalg.norm(n,axis=2),1)
