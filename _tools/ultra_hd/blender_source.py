"""Run only in a private Blender background process. Emit evaluated triangle corners."""
import bpy
import json
import sys
from pathlib import Path

if not bpy.app.background:
    raise RuntimeError("background only")
which, output = sys.argv[sys.argv.index("--")+1:]
obj = bpy.context.scene.objects[which]
scene = bpy.context.scene
if scene.unit_settings.system != 'METRIC' or abs(scene.unit_settings.scale_length-1) > 1e-6:
    raise ValueError("metric scale required")
if obj.type != 'MESH' or obj.parent or any(abs(v-1)>1e-6 for v in obj.scale):
    raise ValueError("apply mesh scale, rotation and parenting")
from mathutils import Matrix
if any(abs(obj.matrix_world[i][j]-Matrix.Identity(4)[i][j])>1e-5 for i in range(4) for j in range(4)):
    raise ValueError("author at local origin with transforms applied")
ev = obj.evaluated_get(bpy.context.evaluated_depsgraph_get())
mesh = ev.to_mesh()
mesh.calc_loop_triangles()
if not mesh.uv_layers.active:
    raise ValueError("UV required")
uv = mesh.uv_layers.active.data
mesh.calc_tangents()
parts = {}
for tri in mesh.loop_triangles:
    name = mesh.materials[tri.material_index].name
    corners = []
    for i in reversed(tri.loops):
        q = mesh.loops[i]
        def xyz(v):
            return [v.x, v.z, v.y]
        corners.append(xyz(mesh.vertices[q.vertex_index].co)+xyz(q.normal)+
                       xyz(q.tangent)+xyz(-q.bitangent)+[uv[i].uv.x, 1-uv[i].uv.y])
    parts.setdefault(name, []).append(corners)
Path(output).write_text(json.dumps(parts,allow_nan=False),encoding="utf8")
ev.to_mesh_clear()
