"""Run in Blender background mode from the repository root, before wolf.py."""

import sys
from pathlib import Path

import bpy
import numpy as np

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root))
import wolf_pack

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.gravity = (0, -9.81, 0)
scene.render.fps = 30
scale = 0.007
jobs = {}


def cloth(name, p, pins, closed, extra):
    h, w = p.shape[:2]
    v = (p * scale).reshape(-1, 3)
    quads = []
    for k in range(h - 1):
        for j in range(w if closed else w - 1):
            i = k * w + j
            b = k * w + (j + 1) % w
            quads.append((i, b, b + w, i + w))
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(v.tolist(), [], quads)
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    scene.collection.objects.link(obj)
    group = obj.vertex_groups.new(name="Seams")
    for i, value in enumerate(pins.ravel()):
        group.add([i], float(value), "REPLACE")
    if closed:
        # Cut longer along the grain, then fit to the shorter seam-to-seam length.
        basis = obj.shape_key_add(name="Cut")
        pattern = obj.shape_key_add(name="Fitted")
        cut = p.copy()
        axis = 0 if name.startswith("sleeve") else 1
        cut[:, :, axis] += 0.19 * (p[:, :, axis] - p[0:1, :, axis])
        basis.data.foreach_set("co", (cut * scale).astype("f").flatten())
        pattern.value = 0
        pattern.keyframe_insert(data_path="value", frame=1)
        pattern.value = 1
        pattern.keyframe_insert(data_path="value", frame=18)
    mod = obj.modifiers.new("Drape", "CLOTH")
    s = mod.settings

    s.quality = 7
    s.mass = 0.16
    s.tension_stiffness = 32
    s.compression_stiffness = 30
    s.shear_stiffness = 12
    s.bending_stiffness = 0.52 if closed else 0.38
    s.air_damping = 4
    s.vertex_group_mass = group.name
    s.pin_stiffness = 10
    s.shrink_min = -extra
    mod.collision_settings.use_collision = False
    jobs[name] = (obj, p, pins)


def panel(name, p):
    h, w = p.shape[:2]
    t, x = np.mgrid[0 : 1 : complex(h), -1 : 1 : complex(w)]
    # Secure back seam, buckle contact patches and the folded edges.
    u = 0.51 if name == "lid" else 0.61
    pins = 0.18 + 0.8 * np.exp(-(((abs(x) - u) / 0.13) ** 2)) * np.exp(
        -(((t - 0.13) / 0.33) ** 2)
    )
    pins[-2:] = 1
    pins[:, [0, -1]] = 0.65
    cloth(name, p, pins, False, 0.078)
    return p


wolf_pack.build(panel)
# Fabric tubes in mm. Separate left and right patterns and seam tension.
for arm in (True, False):
    for sign in [-1, 1]:
        h, w = (55, 48) if arm else (59, 52)
        t, phi = np.mgrid[0 : 1 : complex(h), 0:w]
        phi = phi * 2 * np.pi / w
        if arm:
            knots = [
                [304, 1511, 15, 79, 87],
                [362, 1482, 8, 78, 85],
                [460, 1456, -5, 77, 82],
                [524, 1424, -14, 73, 82],
                [598, 1404, -31, 68, 78],
                [670, 1387, -51, 54, 64],
                [701, 1382, -59, 46, 54],
            ]
        else:
            knots = [
                [275, 178, 12, 64, 78],
                [319, 172, 16, 89, 99],
                [400, 168, 18, 102, 109],
                [510, 159, -8, 93, 116],
                [600, 148, -29, 88, 117],
                [664, 137, -28, 102, 119],
                [722, 124, -23, 110, 118],
            ]
        q = np.array(knots)
        d = q[0, 0] + (q[-1, 0] - q[0, 0]) * t
        a, b, r, s = [np.interp(d, q[:, 0], c) for c in q[:, 1:].T]
        rng = np.random.default_rng(27 + sign + arm * 10)
        fuzz = rng.normal(0, 0.55, t.shape)
        y = a + (r + fuzz) * np.cos(phi)
        z = b + (s + fuzz) * np.sin(phi)
        p = np.stack((d * sign, y, z) if arm else (y * sign, d, z), axis=2)
        pins = 0.115 + 0.07 * np.cos(phi + sign) ** 2
        pins[:2] = pins[-2:] = 1
        pins[2] = pins[-3] = 0.65
        pins[:, w // 4] += 0.055
        cloth(("sleeve" if arm else "leg") + str(sign), p, pins.clip(0, 1), True, 0.018)
for frame in range(1, 31):
    scene.frame_set(frame)
    deps = bpy.context.evaluated_depsgraph_get()
    for obj, _, _ in jobs.values():
        obj.evaluated_get(deps).data.update()
    if frame % 5 == 0:
        print("drape", frame, flush=True)
result = {}
for name, (obj, p, pins) in jobs.items():
    v = np.empty(p.size, "f")
    obj.evaluated_get(deps).data.vertices.foreach_get("co", v)
    delta = v.reshape(p.shape) / scale - p
    print(name, np.percentile(np.linalg.norm(delta, axis=2), [25, 50, 95, 100]))
    assert np.isfinite(delta).all()
    result[name] = delta.astype("f")
    if name.startswith(("leg", "sleeve")):
        result[name + "_rest"] = p.astype("f")
np.savez_compressed(root / "wolf_art/drape.npz", **result)
