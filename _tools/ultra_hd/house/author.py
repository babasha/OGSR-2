"""Recreate the authored local meshes with Blender --background --factory-startup."""
import bpy, bmesh, json, random
from mathutils import Vector, Euler
from math import sin,cos,tau
from pathlib import Path
assert bpy.app.background
bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.context.scene.unit_settings.system='METRIC'
bpy.context.preferences.filepaths.save_version=0
folder=Path(__file__).resolve().parent
rng=random.Random(281)
materials={k:bpy.data.materials.new(k) for k in ('Oak','Zinc','Paint','Linen')}
parts=[]
meta={}
def block(x,y,z,w,d,h,mat='Oak',angle=0,edge=.005,pitch=0):
    bm=bmesh.new()
    bmesh.ops.create_cube(bm,size=1)
    for v in bm.verts:
        v.co=Vector((v.co.x*w,v.co.y*d,v.co.z*h))
    if edge:
        bmesh.ops.bevel(bm,geom=list(bm.edges),offset=min(edge,min(w,d,h)*.24),segments=1,affect='EDGES')
    rot=Euler((pitch,angle,0)).to_matrix()
    for v in bm.verts:
        v.co=rot@v.co+Vector((x,y,z))
    axis=max(range(3),key=(w,d,h).__getitem__)
    parts.append((bm,mat,rot.col[axis].copy(),Vector((x,y,z)),False))

def tube(x,y,rings,mat='Zinc',n=24):
    bm=bmesh.new()
    rows=[[bm.verts.new((x+r*cos(i*tau/n),y+r*sin(i*tau/n),z)) for i in range(n)] for z,r in rings]
    for a,b in zip(rows,rows[1:]):
        for i in range(n):
            f=bm.faces.new([a[i-1],a[i],b[i],b[i-1]])
            f.smooth=True
    bm.faces.new(rows[0][::-1])
    bm.faces.new(rows[-1])
    parts.append((bm,mat,Vector((0,0,1)),Vector((x,y,0)),True))

def finish(name):
    verts=[]; faces=[]; indices=[]; smooth=[]
    mats=sorted({m for bm,m,*_ in parts})
    charts=[]
    for k,(bm,m,long_axis,centre,round_body) in enumerate(parts):
        # Alternate islands within the worn panel texture. Its grain runs along V.
        shift=(.204,.53,.766,.397,.891)[k%5],(.23+.381966*k)%1
        bmesh.ops.triangulate(bm,faces=list(bm.faces))
        bm.verts.index_update()
        for f in bm.faces:
            charts.append((long_axis,centre,shift,round_body))
            faces.append([len(verts)+v.index for v in f.verts])
            indices.append(mats.index(m));smooth.append(f.smooth)
        verts.extend([tuple(v.co) for v in bm.verts])
        bm.free()
    parts.clear()
    bottom=min(v[2] for v in verts)
    mesh=bpy.data.meshes.new(name)
    mesh.from_pydata([(x,y,z-bottom) for x,y,z in verts],[],faces)
    for m in mats: mesh.materials.append(materials[m])
    mesh.update()
    uv=mesh.uv_layers.new()
    for i,f in enumerate(mesh.polygons):
        f.material_index=indices[i]
        f.use_smooth=smooth[i]
        axis,centre,shift,round_body=charts[i]
        if abs(f.normal.dot(axis))>.9999:
            # No end-grain scan available. Use a separate weathered cut island.
            axis=Vector((1,0,0)) if abs(f.normal.x)<.92 else Vector((0,1,0))
            shift=(.412,.327)
        a=axis.cross(f.normal).normalized()
        b=f.normal.cross(a)
        if round_body and abs(f.normal.z)<.9999:
            # Arc offset at the middle of a stave, including the seam at +/- pi.
            from math import atan2
            mid=f.center-centre
            shift=(.3+.65*mid.xy.length*atan2(mid.y,mid.x),shift[1])
        for j in f.loop_indices:
            p=mesh.vertices[mesh.loops[j].vertex_index].co+Vector((0,0,bottom))-centre
            uv.data[j].uv=(p.dot(a)*.65+shift[0],p.dot(b)*.65+shift[1])
    obj=bpy.data.objects.new(name,mesh)
    bpy.context.collection.objects.link(obj)
    meta[name]=[mats,len(faces),[min(t) for t in zip(*verts)],[max(t) for t in zip(*verts)]]
    print(name,len(faces))

for side in [-1,1]:
    x=side*.61
    for y in [-.138,.138]:
        block(x,y,.214,.073,.068,.428,'Paint',side*.041)
    block(x,0,.396,.087,.417,.071)
    block(x,0,.147,.068,.35,.052)
block(0,0,.15,1.296,.044,.076)
for i in range(3):
    block(0,(i-1)*.148,.45,1.56-rng.random()*.02,.14,.042,'Oak',.001*(i-1))
    for x in [-.61,.61]:tube(x,(i-1)*.148,[(.469,.006),(.473,.006)],n=10)
finish('Bench')

for x in [-.435,.435]:
    for y in [-.164,.164]:block(x,y,.852,.052,.052,1.704,'Paint')
for i in range(5):
    z=.09+.38*i
    for y in [-.098,.098]:block(0,y,z,.923,.19,.032,'Oak')
    block(0,.197,z+.048,.88,.023,.078,'Paint')
for j in range(3):
    x=(j-1)*.17
    tube(x,0,[(.486,.061),(.492,.065),(.603,.064),(.608,.067),(.618,.067),(.621,.058),(.49,.058)],n=16)
for i in range(4):
    block(.15-i*.008,-.03,.891+i*.055,.32,.235,.05,'Linen',.013)
finish('Shelves')

for x in [-.31,.31]:
    for y in [-.205,.205]:block(x,y,.234,.049,.049,.468)
for i in range(4):
    for y in [-.242,.242]:block(0,y,.066+.115*i,.72,.024,.108,'Paint',rng.uniform(-.004,.004))
    for x in [-.345,.345]:block(x,0,.066+.115*i,.023,.457,.108,'Paint')
for i in range(5):block((i-2)*.134,0,.024,.126,.46,.027)
for x in [-.25,.25]:
    for y in [-.26,.26]:block(x,y,.235,.058,.015,.455,'Oak')
finish('Crate')

tube(0,0,[(0,.22),(.04,.222),(.17,.246),(.36,.257),(.55,.246),(.68,.223),(.7,.222),(.7,.204),(.676,.204)],'Paint',32)
for z,radius in [(.06,.233),(.21,.255),(.51,.255),(.65,.235)]:
    tube(0,0,[(z-.016,radius-.006),(z-.014,radius),(z+.014,radius),(z+.016,radius-.006)],n=32)
tube(.09,0,[(.678,.032),(.69,.03)],n=16)
finish('Cask')

for i in range(2):block((i-.5)*.432,0,1.125,.049,.088,2.25,'Oak',.003*i)
for i in range(7):block(0,-.035,.186+.303*i,.535,.056,.05,'Paint',rng.uniform(-.012,.012))
finish('Ladder')

for i in range(3):block(0,(i-1)*.106,.782,1.04,.101,.028,'Paint')
for x in [-.418,.418]:
    block(x,0,.389,.072,.247,.778)
    block(x,0,.042,.124,.354,.084)
block(0,0,.248,.91,.044,.103)
tube(.18,0,[(.796,.105),(.808,.107),(.967,.132),(.974,.14),(.984,.14),(.984,.123),(.811,.096)])
finish('Washstand')

for i in range(5):
    block(0,0,i*.071+.034,.55-i*.021,.334,.064,'Linen',rng.uniform(-.009,.009),.014)
    block(0,-.161,i*.071+.036,.53-i*.021,.027,.018,'Linen')
finish('Blankets')
bpy.ops.wm.save_as_mainfile(filepath=str(folder/'joinery.blend'),compress=True)
(folder/'objects.json').write_text(json.dumps(meta,indent=2))
