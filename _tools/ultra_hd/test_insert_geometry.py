"""CPU contract tests for the offline OGF cutter."""
import tempfile
import unittest
from collections import Counter
from pathlib import Path
import numpy as np

from build_insert import export
from insert_geometry import V, chart, split, compile_inserts
from surface_mask import digest


def boundary(faces):
    edges = Counter(tuple(sorted((tuple(f[i]),tuple(f[(i+1)%3]))))
                    for f in faces for i in range(3))
    assert max(edges.values()) <= 2
    return {e for e,n in edges.items() if n == 1}


class Inserts(unittest.TestCase):
    def test_bevel_density(self):
        from insert_geometry import ogf
        for z in (0., .02, .2):
            face = np.array([[0.,0.,0.],[.2,.04,z],[.05,.1,-z]])
            _, verts = next(ogf(export({'plaster':[face]})))
            edges = verts - np.roll(verts, 1, axis=0)
            np.testing.assert_allclose(np.linalg.norm(edges[:,:3],axis=1),
                                       np.linalg.norm(edges[:,6:],axis=1),rtol=1e-6)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.item = dict(origin=[0,0,0],normal=[0,-.6,.8],right=[1,0,0],ogf='custom.ogf')
        rim = np.array([[-.32,-.2,0],[.15,-.31,0],[.28,.16,0],[-.09,.09,0],[-.25,.18,0]])
        faces = [np.array([a,b,[0,0,-.041]]) for a,b in zip(rim,np.roll(rim,-1,axis=0))]
        (self.folder/'custom.ogf').write_bytes(export({'wood':faces}))
        self.xyz = np.array([[-1,-.8,-.6],[1,-.8,-.6],[1,.8,.6],[-1,.8,.6]],dtype='<f4')
        self.rows = np.zeros((4,19))
        self.rows[:,:3] = self.xyz
        self.rows[:,6] = 120+60*self.xyz[:,0]
        self.rows[:,17] = self.xyz[:,0]*1000
        self.rows[:,18] = np.array([-200,-200,200,200])
        self.faces = [[0,1,2],[2,3,0]]

    def test_readable_marker(self):
        # A flat marker has exact XY UVs. Bevels use their own metric plane.
        marker_face = np.array([[0.,0.,0.],[.12,0.,0.],[0.,.19,0.]])
        (self.folder/'custom.ogf').write_bytes(export({'wood':[marker_face]}))
        for normal, up in [([0,0,-1],[0,1,0]), ([0,1,0],[0,0,1]),
                           ([0,.6,-.8],[0,.8,.6])]:
            n = np.array(normal)
            chart_data = chart(dict(self.item, normal=normal), self.folder)
            axes = chart_data[1]
            self.assertAlmostEqual(np.linalg.det(axes), -1)
            marker = np.array([[0,0,0],[.12,0,0],[0,.19,0]]) @ axes
            np.testing.assert_allclose(marker[1], [.12,0,0])
            np.testing.assert_allclose(marker[2], np.array(up)*.19)
            rows = self.rows[:3].copy()
            rows[:,:3] = np.array([[-2,-1,0],[0,2,0],[2,-1,0]]) @ axes
            count = 0
            for _,tex,verts,_ in split(rows,[chart_data],{}):
                if not tex:
                    continue
                count += 1
                decoded = [V.unpack(raw) for raw in verts]
                a,b,c = [np.array(v[:3]) for v in decoded]
                self.assertGreater(np.cross(b-a,c-a) @ n, 0)
                for v in decoded:
                    xyz = np.array(v[:3])
                    uv = (np.array(v[15:17])+np.array([v[10],v[14]])/255)/1024
                    np.testing.assert_allclose(uv,[xyz[0],-xyz@up],atol=3e-6)
                    N,T,B = [np.array(v[i:i+3][::-1])/127.5-1 for i in (3,7,11)]
                    self.assertGreater(np.cross(T,B) @ N, .97)
                    self.assertGreater(T[0], 0)
                    self.assertLess(B @ up, 0)
            self.assertGreater(count,0)

    def test_inherit_uv(self):
        self.rows[:, 15:17] = self.rows[:, [0, 1]] * [354, -213]
        self.rows[:, [10, 14]] = [49, 173]
        seen = 0
        for ids in self.faces:
            for _, tex, vertices, _ in split(self.rows[ids], [chart(self.item, self.folder)], {}, {0}):
                if not tex:
                    continue
                for raw in vertices:
                    v = V.unpack(raw)
                    uv = np.array(v[15:17])+np.array([v[10], v[14]])/255
                    # Orthogonal projection onto the original inclined leaf.
                    y = v[1]*.64 + v[2]*.48
                    np.testing.assert_allclose(uv, [354*v[0]+49/255, -213*y+173/255], atol=.002)
                    seen += 1
        self.assertGreater(seen, 0)

    def test_seam_and_baked(self):
        charts = [chart(self.item,self.folder)]
        result = []
        weld = {}
        for face in self.faces:
            for _,_,verts,_ in split(self.rows[face],charts,weld):
                pts = []
                for raw in verts:
                    v = V.unpack(raw)
                    self.assertAlmostEqual(v[6],120+60*v[0],delta=.501)
                    self.assertAlmostEqual(v[17],1000*v[0],delta=.501)
                    self.assertAlmostEqual(v[18],200*(.8*v[1]+.6*v[2]),delta=.501)
                    pts.append(v[:3])
                result.append(pts)
        self.assertGreater(len(result),6)
        self.assertEqual(boundary(result),boundary(self.xyz[self.faces]))

    def test_merge(self):
        items = [dict(self.item,origin=[x,0,0]) for x in [-.45,.45]]
        charts = [chart(item,self.folder) for item in items]
        donor = self.rows[:3].copy()
        donor[:,:3] = [[-2,-.8,-.6],[2,-.8,-.6],[0,1.6,1.2]]
        self.assertEqual({k for k,*_ in split(donor,charts,{})},{-1,0,1})
        with self.assertRaisesRegex(ValueError,'overlapping'):
            list(split(donor,charts*2,{}))

    def test_multiple_leaves(self):
        def leaf(i,face):
            raw=b''.join(V.pack(*r[:3],*map(round,r[3:])) for r in self.rows)
            idx=np.array([face],dtype='<u2')
            return i,('wall',f'lmap{i}'),raw,idx.tobytes(),self.xyz,idx,[0]
        pieces=[leaf(i,f) for i,f in enumerate(self.faces)]
        blob=compile_inserts(pieces,[self.item],self.folder,digest)
        self.assertEqual(blob[:8],b'HDM2\x02\x00\x00\x00')
        with self.assertRaisesRegex(ValueError,'coverage'):
            compile_inserts(pieces[:1],[self.item],self.folder,digest)


    def test_painted_board_phase(self):
        from build_insert import generate
        from insert_geometry import ogf
        spec = dict(seed=8, shape="boards", wood="oak", size=[2., 3.],
                    u_at_center=.2, du_dx=-.5, seam_u=[.05,.85])
        path = self.folder/"phase.ogf"
        path.write_bytes(generate(spec))
        points = np.vstack([face for _, face in ogf(path.read_bytes())])
        seams = np.unique(points[(points[:,2]==0)&(np.abs(points[:,1])<1.5),0])
        np.testing.assert_allclose(seams, [-1.,.3,.7,1.], atol=1e-6)
        with self.assertRaisesRegex(ValueError,"narrow"):
            generate(dict(spec,seam_u=[.05,.051]))


if __name__=='__main__':
    unittest.main()
