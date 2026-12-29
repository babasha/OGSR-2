"""Synthetic CFORM fixture. No game or GPU needed."""
import unittest
from unittest.mock import patch
import numpy as np
from habitat import Habitat

class GeneratorTest(unittest.TestCase):
    def generate(self,seed=37):
        # A sloped street with a shelter and a disjoint fence.
        v=[]; faces=[]
        def quad(a,b,c,d):
            i=len(v)
            v.extend((a,b,c,d))
            faces.extend(((i,i+1,i+2),(i,i+2,i+3)))
        for z in range(-6,6):
            quad((0,0,z),(12,.33,z),(12,.33,z+1),(0,0,z+1))
        quad((2,2,3),(5,2,3),(5,2,5),(2,2,5))
        quad((7,0,-4),(10,0,-4),(10,1,-4),(7,1,-4))
        with patch("habitat.extract"),patch("habitat.load",return_value=(np.array(v,float),np.array(faces))):
            return Habitat(None,None,(0,-6),(12,12),np.zeros_like,seed)
    def test_road_and_obstacles(self):
        env=self.generate()
        for x,z in [(3,4),(8,-4)]:
            self.assertEqual(env.mask[env.index(x,z)],0.)
        self.assertGreater(env.mask[env.index(8,-3.5)],.35)
        self.assertGreater(env.moisture.mean(),.08)
    def test_repeatability(self):
        a,b,c=self.generate(),self.generate(),self.generate(38)
        np.testing.assert_array_equal(a.moisture,b.moisture)
        self.assertTrue(np.isfinite(a.moisture).all())
        self.assertGreater(np.mean(abs(a.moisture-c.moisture)),.03)

    def test_fine_field(self):
        from ecology import field
        from pathlib import Path
        import tempfile,json
        rules=json.loads(Path(__file__).with_name("rookie.json").read_text())
        rules.pop("exclude_ground_materials",None)
        rules["plots"]={"test":[0,-6,12,12]}
        rules["road"]=[[0,0],[12,0]]
        env=self.generate()
        blank=np.zeros_like(env.height)
        with tempfile.TemporaryDirectory() as folder, patch("ecology.Habitat",return_value=env), patch("ecology.navigation",return_value=()), patch("ecology.traffic",return_value=blank), patch("ecology.crowns",return_value=blank):
            def sample():
                return field(Path(folder)/"gamedata/levels/example",rules,"test",Path(folder))[1]
            tile=sample()
            np.testing.assert_array_equal(tile,sample())
            self.assertEqual(tile.shape,(96,96,8))
            self.assertLess(tile[:,:,4:].max(),18)
            self.assertFalse(tile[40:43,:,:4].any())
            self.assertGreater(tile[9:17,:,:4].max(),0)
            rules["plots"]["test"][2]=13
            with self.assertRaises(ValueError):sample()

    def test_caster_prefix(self):
        # Match vsm_bin_work / vsm_grass_bin, including empty runs and type 63.
        rng=np.random.default_rng(681)
        for count in (1,21,32,39,57,64):
            size=np.zeros(64,dtype=int)
            size[:count]=rng.integers(0,6,count)
            size[count-1]=1
            start=np.cumsum(size)-size
            for group,want in enumerate(np.repeat(np.arange(64),size)):
                type_id=0
                for step in (32,16,8,4,2,1):
                    if start[type_id+step]<=group:type_id+=step
                self.assertEqual(type_id,want)
    def test_leaf_occlusion_spans_the_lamina(self):
        from scans import fill_leaves
        grid=np.zeros((11,11,11),dtype='u1')
        fill_leaves(grid,np.array([[1.,6.,1.],[9.,6.,1.],[1.,6.,9.]]),np.array([[0,1,2]]))
        self.assertTrue(grid[2:5,6,2:5].all())
        self.assertFalse(grid[8,6,8])
        self.assertFalse(grid[:,5,:].any())

    def test_canopy_markers(self):
        from ecology import canopy_markers
        grid=np.zeros((16,48,8),dtype='u1')
        grid[:,:,4:]=[39,40,41,42]
        grid[:,:16,2]=255
        grid[:,16:32,:2]=255
        grid[:8,32:,2]=255
        np.testing.assert_array_equal(canopy_markers(grid,39,[.1,.5,.6,.3]),[[41,42,42]])
        grid[0,0,4]=64
        with self.assertRaises(ValueError):canopy_markers(grid,39,[.1,.5,.6,.3])

    def test_leaf_geometry(self):
        from scans import canopy,tuft
        for model,height in ((canopy,.64),(tuft,.38)):
            for variant in range(3):
                p,uv,n,tri=model(np.random.default_rng(19),height,variant)
                self.assertTrue((uv>=0).all() and (uv<=1).all())
                np.testing.assert_allclose(np.linalg.norm(n,axis=1),1.)
                a,b,c=p[tri].transpose(1,0,2)
                face=np.cross(b-a,c-a)
                self.assertGreater(np.linalg.norm(face,axis=1).min(),1e-10)
                self.assertTrue(((face*n[tri].mean(1)).sum(1)>0).all())
                self.assertGreater(np.ptp(n[:,1]),.9)
    def test_weathered_skirt(self):
        from scans import tuft
        for variant,height in enumerate((.55,.63,.56)):
            p,uv,_,_=tuft(np.random.default_rng([498,1,variant,1]),height,variant)
            # Each near blade has eight rings with three vertices per ring.
            count=np.count_nonzero((uv[:,0]<.48)&(uv[:,1]>.93))//3
            y=p[:24*count,1].reshape(count,8,3)[:,:,1]
            pigment=uv[:24*count,0].reshape(count,8,3)[:,0,1]/.48
            sheath=(pigment>.57)&(pigment<.78)
            self.assertTrue(.15<sheath.mean()<.4)
            self.assertLess(np.median(y[sheath].max(1)),np.median(y[pigment<.54].max(1)))
            self.assertGreater(np.mean(y[sheath].max(1)-y[sheath,-1]>.01),.75)
            self.assertTrue((y[:,-1]>=y[:,0]).all())

    def test_dry_cuticle(self):
        from scans import dry_leaf_roughness
        scan=np.array([0.,.35,.47,.55,.79,1.])
        fresh=dry_leaf_roughness(scan,0.)
        aged=dry_leaf_roughness(scan,1.)
        self.assertTrue(np.all(np.diff(fresh)>0))
        self.assertTrue(np.all(aged>=fresh))
        self.assertTrue(np.all((fresh>=.48)&(aged<=.85)))
        self.assertGreater(aged[2],fresh[2]+.1)

    def test_nettle_veins(self):
        from scans import canopy
        for variant in (1,2):
            p,uv,n,tri=canopy(np.random.default_rng([498,2,variant,1]),.63,variant)
            # Three separate leaf islands. A triangle spanning a gap would
            # sample the alpha cut between scans and split the leaf in two.
            self.assertTrue((np.ptp(uv[tri]*512,axis=1)<20).all())
            for base,tip in [((245,418),(244,340)),((106,191),(35,199)),((85,77),(26,77))]:
                roots=p[np.all(uv*512==base,axis=1)]
                tips=p[np.all(uv*512==tip,axis=1)]
                self.assertGreater(len(roots),1)
                self.assertEqual(len(roots),len(tips))
                self.assertGreater(np.min(np.linalg.norm(tips-roots,axis=1)),.035)

    def test_near_and_far_blades(self):
        from scans import tuft,record
        import struct
        for variant in range(3):
            p,uv,n,faces=tuft(np.random.default_rng(39),.41,variant)
            blades=np.count_nonzero((uv[:,0]<.48)&(uv[:,1]>.93))//3
            self.assertTrue(150<=blades<=400)
            self.assertGreater(np.linalg.norm(n[0]-n[2]),1.)
            q,t,m,idx=tuft(np.random.default_rng(39),.41,variant,far=True)
            self.assertLess(len(idx),len(faces)/4)
            data=record('test',1,np.c_[q,t],idx,False,18)
            flags=struct.unpack_from('<I',data.split(bytes(1),2)[2])[0]
            self.assertEqual(flags>>16,0x4844)
            self.assertEqual((flags>>1)&127,18)

    def test_canopy_marker_preserves_family_and_lod(self):
        import struct
        from scans import record
        def flags(family,enabled):
            data=record('test',family,np.zeros((3,5)),np.array([[0,1,2]]),True,18,canopy=enabled)
            return struct.unpack_from('<I',data.split(bytes(1),2)[2])[0]
        for family in range(6):
            self.assertEqual(flags(family,True)^flags(family,False),1<<15)
            self.assertEqual((flags(family,True)>>8)&127,family)
        with self.assertRaises(ValueError):flags(128,False)

    def test_lod_winding_after_oct_encoding(self):
        from scans import tuft,leaf_attributes
        for family,height in [(0,.21),(1,.53),(4,.69)]:
            p,uv,n,tri=tuft(np.random.default_rng(2100+family),height,far=True)
            code=-leaf_attributes(p,uv,n,False).astype("f").astype("i")
            xy=((code>>13)&127)/63.5-1.
            z=1.-abs(xy).sum(1)
            xy+=np.where(xy>=0,1.,-1.)*np.minimum(z,0.)[:,None]
            normals=np.c_[xy,z]
            normals/=np.linalg.norm(normals,axis=1,keepdims=True)
            a,b,c=p[tri].transpose(1,0,2)
            self.assertTrue(((np.cross(b-a,c-a)*normals[tri].mean(1)).sum(1)>0).all())
    def test_tussock_shoulders(self):
        from scans import tuft
        for j in range(3):
            p,uv,n,tri=tuft(np.random.default_rng([498,1,j,1]),.55,j)
            # Centre vertex on each folded blade, eight rings from root to tip.
            roots=np.flatnonzero((uv[:,1]>.93)&(uv[:,0]<.48))[1::3]
            path=p[roots[:,None]+np.arange(8)*3]
            rise=path[:,:,1]-path[:,0:1,1]
            self.assertGreater(rise[:,-1].min(),0.)
            self.assertGreater(np.mean(rise.max(1)-rise[:,-1]>.02),.30)
            self.assertGreater(np.mean(rise[:,-1]>.2),.15)

    def test_fans_and_culms(self):
        from scans import tuft
        for variant in range(3):
            p,uv,n,tri=tuft(np.random.default_rng(49),.53,variant)
            roots=p[(uv[:,1]>.93)&(uv[:,0]<.48)]
            self.assertGreater(np.ptp(roots[:,[0,2]],axis=0).max(),.045)
            self.assertLess(roots[:,1].max(),0.)
            self.assertTrue(np.isfinite(n).all())
            self.assertGreater(len(p)-len(roots)*8-65*9,0)
            repeat=tuft(np.random.default_rng(49),.53,variant)
            for x,y in zip((p,uv,n,tri),repeat):
                np.testing.assert_array_equal(x,y)

    def test_contact_packing(self):
        from scans import pack_contact
        code=np.arange(1024,dtype=np.uint32)
        visibility=((code[:,None]>>np.arange(0,10,2))&3)/3.
        legacy=-np.random.default_rng(19).integers(8388608,16777216,(len(code),2))
        raw=pack_contact(legacy,visibility).astype('<f4')
        self.assertTrue(np.isfinite(raw).all())
        bits=raw.view('<u4')
        np.testing.assert_array_equal(bits&0x7fffff,(-legacy)&0x7fffff)
        e=((bits>>23)&255)-151
        np.testing.assert_array_equal(e[:,0]+32*e[:,1],code)

    def test_contact_direction_and_limits(self):
        from scans import contact_cones
        def plane(x):
            return [[x,-.05,-.05],[x,.06,-.05],[x,.06,.05],[x,-.05,.05]]
        # A single connected blade must not cast a shadow onto itself.
        receiver=[[0.,0.,0.],[0.,.01,.01],[0.,.01,-.01]]
        single=contact_cones(np.array(receiver),np.array([[0,1,2]]))
        self.assertTrue((single==1).all())
        faces=np.array([[0,1,2],[3,4,5],[3,5,6]])
        near=contact_cones(np.array(receiver+plane(.025)),faces)
        self.assertLess(near[0,0],.25)
        self.assertEqual(near[0,1],1.)
        far=contact_cones(np.array(receiver+plane(.12)),faces)
        self.assertTrue((far[0]==1).all())

    def test_cutout_sky_and_direct(self):
        from scans import contact_cones
        p=np.array([[0.,0.,0.],[0.,.01,.01],[0.,.01,-.01],
                    [-.1,.03,-.1],[.1,.03,-.1],[.1,.03,.1],[-.1,.03,.1]])
        faces=np.array([[0,1,2],[3,4,5],[3,5,6]])
        uv=np.array([[0.,0.]]*4+[[1.,0.],[1.,1.],[0.,1.]])
        mask=np.full((64,64),255,np.uint8)
        opaque,closed=contact_cones(p,faces,True,uv,mask)
        mask[14:50,14:50]=0
        hole,opened=contact_cones(p,faces,True,uv,mask)
        self.assertEqual(opaque[0,4],0.)
        self.assertEqual(hole[0,4],1.)
        self.assertGreater(opened[0]-closed[0],.5)

    def test_sky_uses_shape_not_height(self):
        from scans import contact_cones
        p=np.array([[0.,0.,0.],[0.,.01,.01],[0.,.01,-.01],
                    [-.1,.03,-.1],[.1,.03,-.1],[.1,.03,.1],[-.1,.03,.1]])
        faces=np.array([[0,1,2],[3,4,5],[3,5,6]])
        _,covered=contact_cones(p,faces,sky=True)
        p[3:,0]+=.35
        _,open_sky=contact_cones(p,faces,sky=True)
        self.assertLess(covered[0],.25)
        self.assertEqual(open_sky[0],1.)

    def test_leaf_packing(self):
        from scans import leaf_attributes,tuft
        p,uv,n,faces=tuft(np.random.default_rng(5),.49)
        self.assertTrue((np.linalg.norm(np.cross(p[faces[:,1]]-p[faces[:,0]],p[faces[:,2]]-p[faces[:,0]]),axis=1)>0).all())
        code=-leaf_attributes(p,uv,n,True).astype("f").astype("i")
        self.assertTrue(np.all((code>=8388608)&(code<16777216)))
        np.testing.assert_allclose(((code&8191)+.5)/8192,uv,atol=1./8192)
        meta=(code>>13)&1023
        a=meta[:,0]//128+8*(meta[:,1]//128)
        self.assertTrue((a>=32).all())
        self.assertGreater(a[p[:,1]>.24].mean(),a[p[:,1]<.03].mean())
        xy=(meta&127)/63.5-1.
        z=1.-abs(xy).sum(1)
        xy+=np.where(xy>=0,1.,-1.)*np.minimum(z,0.)[:,None]
        q=np.c_[xy,z]
        cos=(q*n).sum(1)/np.linalg.norm(q,axis=1)/np.linalg.norm(n,axis=1)
        self.assertGreater(cos.min(),.999)

if __name__=="__main__":
    unittest.main()
