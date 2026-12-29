import tempfile
import unittest
from pathlib import Path
import numpy as np
from build_hd import traced_count, validate_pane, check_proxy, check_budget, validate_height, material_warnings, safe, validate_source
from hd_geometry import validate, masks, height_weights, shape_bytes, author, limits, discrepancy, physics_errors


class BundleTests(unittest.TestCase):
    def test_mixed_rt_residency(self):
        rows={"leaf":{"ray_tracing":"false"},"straw":{"ray_tracing":False},"beam":{}}
        self.assertEqual(traced_count(rows,["leaf","straw"]),0)
        self.assertEqual(traced_count(rows,list(rows)),1)

    def test_thin_glass(self):
        row=dict(cast_shadow=False, ray_tracing=False)
        cfg=dict(category="clutter", thin_glass=True)
        validate_pane("pane",cfg,row)
        for change in (dict(cast_shadow=True),dict(ray_tracing=True),dict(mode="OVERLAY"),dict(rt_proxy="pane")):
            with self.assertRaises(ValueError):
                validate_pane("pane",cfg,row | change)
        with self.assertRaises(ValueError):
            validate_pane("opaque",{},row)

    def test_patch_shape(self):
        import struct
        from build_hd import validate_patch_shapes
        with tempfile.TemporaryDirectory() as folder:
            library=Path(folder)/"library.txt"
            library.write_text("panel hd/panel 1 .5 0 .01 .4 .1 .1 .1 .1 31 patch_shape")
            header=struct.pack("<4sIIQIIIII8sII", b"HDM2",1,0,1,3,1,0,1,8,b"hd/panel",3,3)
            def verify(tag,weight):
                v=bytes(16)+tag+bytes([0,weight])+bytes(11)
                validate_patch_shapes(header+v*3+struct.pack("<HHHQ",0,1,2,0), library)
            verify(bytes([0x72,0x85,0xad]),7)
            with self.assertRaisesRegex(ValueError,"missing shape"):
                verify(bytes(3),7)
            with self.assertRaisesRegex(ValueError,"empty shape"):
                verify(bytes([2,5,13]),0)

    def test_invalid_cli_is_atomic(self):
        import sys, subprocess
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            recipe=root/"bad.json"
            recipe.write_text('{"version":-1,"models":{}}',encoding="utf8")
            out=root/"bundle"
            result=subprocess.run([sys.executable,"-B",str(Path(__file__).with_name("build_hd.py")),
                str(recipe),folder,str(out),"--decoder","unused","--simplifier","unused"],
                capture_output=True,text=True)
            self.assertNotEqual(result.returncode,0)
            self.assertIn("unsupported recipe version",result.stderr)
            self.assertFalse(out.exists())

    def test_mask_library(self):
        from build_hd import validate_masks
        from hd_geometry import leaf
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"part.ogf"
            lib=Path(folder)/"library.txt"
            path.write_bytes(leaf(self.v,self.f,"oak",np.ones((3,4))))
            lib.write_text("@ oak Missing",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"shape masks require HD"):
                validate_masks(path,lib)
            lib.write_text("Wood wood 1 .5 0 0 0 0 0 0 0 31\n@ oak Wood",encoding="utf8")
            validate_masks(path,lib)

    def setUp(self):
        self.v=np.array([[x,0,z,0,1,0,1,0,0,0,0,1,x,z] for x,z in [(0,0),(0,1),(1,0)]],float)
        self.f=np.array([[0,1,2]])
        self.spec=dict(scale_m=1,materials={'mat':dict(texture='wood',size=[512,512],density=512)})

    def reject(self,match):
        with self.assertRaisesRegex(ValueError,match):
            validate(self.v,self.f,512,[512,512])

    def test_scale(self):
        with self.assertRaisesRegex(ValueError,'scale'):
            author({},dict(self.spec,scale_m=.01))

    def test_support(self):
        with self.assertRaisesRegex(ValueError,'pivot'):
            author({'mat':self.v},dict(self.spec,pivot=[0,.2,0]))

    def test_area(self):
        self.v[0]=self.v[2]
        self.reject('zero-area')

    def test_uv(self):
        self.v[:,12]=0
        self.reject('UV')

    def test_normal(self):
        self.v[0,4]=0
        self.reject('normal')

    def test_tangent(self):
        self.v[0,6]=0
        self.reject('basis')

    def test_density(self):
        self.v[:,12:]*=2
        self.reject('density')

    def test_index(self):
        self.f[0,0]=3
        self.reject('index')

    def test_item(self):
        with self.assertRaisesRegex(ValueError,'model'):
            limits(700,1,700,600,150000)

    def test_rt_key(self):
        limits(131072,16384,1,140000,10)
        with self.assertRaisesRegex(ValueError,'model'):
            limits(131073,1,1,140000,10)

    def test_placement_limit(self):
        with self.assertRaisesRegex(ValueError,'placement'):
            limits(1,16385,1,1,1)

    def test_house(self):
        with self.assertRaisesRegex(ValueError,'house'):
            limits(5,1,11,10,10)

    def test_missing_proxy(self):
        with self.assertRaisesRegex(ValueError,'missing'):
            check_proxy(1000,0)

    def test_proxy_budget(self):
        check_proxy(1000,300)
        with self.assertRaisesRegex(ValueError,'30%'):
            check_proxy(1000,301)

    def test_memory(self):
        check_budget(500000000,500)
        with self.assertRaisesRegex(ValueError,'memory'):
            check_budget(500000001,500)

    def test_physics(self):
        self.assertEqual(discrepancy([[0,0,0],[1,1,1]],[[0,.03,0],[1.04,1,1]]),[(1,0,4.)])

    def test_physics_surface(self):
        t=self.v[self.f,:3]
        v=np.array([[.2,.03,.2],[.2,.04,.2],[.8,0,.8]])
        self.assertEqual(physics_errors(v,t),[(1,4.),(2,42.4264)])

    def test_height(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            np.save(root/'a.npy',np.array([[-1.,0.,1.]]))
            tile={'zero':0,'scale_m':.01,'file':'a.npy'}
            validate_height(root,dict(tile=tile,damage=tile))
            for bad in (dict(zero=1),dict(scale_m=.025)):
                with self.assertRaises(ValueError):
                    validate_height(root,dict(tile={**tile,**bad}))
            np.save(root/'a.npy',np.array([[2.]]))
            with self.assertRaisesRegex(ValueError,'signed'):
                validate_height(root,dict(tile=tile))

    def test_seams(self):
        w,bound=masks(self.v,self.f,0)
        self.assertTrue(bound.all())
        with self.assertRaisesRegex(ValueError,'seam'):
            height_weights(bound,1)
        self.assertEqual(shape_bytes(np.array([[1,0,1,0.]])),bytes([240,240]))
        self.assertEqual(shape_bytes(np.ones((1,4))),bytes(2))

    def test_texture_reuse(self):
        m=dict(surface='wood',materials={'mat':{'texture':'oak'}})
        n=dict(surface='wood',materials={'mat':{'texture':'elm'}})
        self.assertTrue(material_warnings(dict(a=m,b=n)))
        with self.assertRaisesRegex(ValueError,'shared'):
            material_warnings(dict(a=m,b=n,c=dict(variants=['a','b'])))
        self.assertFalse(material_warnings(dict(a=m,b=m,c=dict(variants=['a','b']))))

    def test_path(self):
        with self.assertRaisesRegex(ValueError,'outside'):
            safe(Path.cwd(),'../unrelated')

    def test_legacy_hash(self):
        with self.assertRaisesRegex(ValueError,'hash'):
            validate_source({})


if __name__=='__main__':
    unittest.main()
