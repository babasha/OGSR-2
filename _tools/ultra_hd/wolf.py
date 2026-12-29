"""Build Wolf from the local Gunslinger archives and three registered art sheets."""

import sys
from io import BytesIO
from itertools import pairwise

import cv2
import lz4.block
import lz4.frame
import wolf_sew
from mesh import M, Path, beam, block, chunks, face, mk, np, st
from PIL import Image
from PySquashfsImage import SquashFsImage

game, art, out = map(Path, sys.argv[1:])
lz4.frame.decompress = lambda src: lz4.block.decompress(src, uncompressed_size=1048576)


def archive(name):
    return SquashFsImage.from_file(str(game / ("gamedata.sq_" + name)))


names = ["wolfker", "ryukzak", "face_wolf"]
tex = out / "textures/act"
tex.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(150)


def material(i, old):
    # Align new stitching, eyelids and pockets with the original UVs.
    new = Image.open(art / (names[i] + ".png")).convert("RGB")
    w, h = old.size
    W, H = (2048, 1024) if i == 2 else (2048, 2048)

    def gray(im):
        return np.array(im.resize((w, h)).convert("L"))

    flow = cv2.calcOpticalFlowFarneback(
        gray(old), gray(new), None, 0.5, 5, 39, 6, 7, 1.5, 0
    )
    y, x = np.mgrid[:H, :W].astype("f")
    coords = np.dstack((x, y)) + cv2.resize(flow, (W, H)) * float(W / w)
    rgb = cv2.remap(
        np.array(new.resize((W, H))),
        coords.astype("f"),
        None,
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    ).astype("f")
    x /= W
    y /= H
    l = rgb.mean(2)

    def noise(n):
        return cv2.resize(
            rng.standard_normal((n, n)).astype("f"),
            (W, H),
            interpolation=cv2.INTER_CUBIC,
        )

    def sat(a):
        return np.clip(a, 0, 1)

    edge = sat((l - cv2.GaussianBlur(l, (0, 0), 4)) / 42)
    if i == 2:
        gloss = 0.21 + 0.14 * edge + 0.23 * ((x < 0.1) & (y > 0.82))
        rgb[:, :205] = np.asarray(old.convert("RGB").resize((W, H)))[:, :205]
    else:
        grit = noise(500)
        field = noise(14) * 0.56 + noise(65) * 0.34 + grit * 0.24
        boot = ((x < 0.27) & (y > 0.824)) if i == 0 else (y > 0.86)
        soil = sat(field + 0.55 * boot - 0.53)
        dust = sat(noise(19) * 0.42 + grit * 0.15 - 0.16)
        scuff = edge * sat(noise(38) + 0.5)
        rgb = rgb * (1 - soil[:, :, None] * 0.56) + soil[:, :, None] * [34, 25, 16]
        rgb += dust[:, :, None] * [16, 13, 9] + scuff[:, :, None] * [24, 21, 16]
        if i == 0:
            metal = ((x < 0.115) & (y > 0.42) & (y < 0.51)) | (
                (x > 0.535) & (x < 0.72) & (y > 0.31) & (y < 0.34)
            )
            leather = boot | ((y > 0.42) & (y < 0.51) & (x < 0.53))
        else:
            metal = (x > 0.70) & (x < 0.79) & (y > 0.57) & (y < 0.66)
            leather = False
        gloss = sat(0.11 + 0.34 * leather + 0.65 * metal + 0.24 * scuff - 0.19 * soil)
    if i == 1:
        rgb = np.asarray(
            Image.open(art / "pack.png").convert("RGB").resize((W, H))
        ).astype("f")
        l = rgb.mean(2)
        gloss = np.where(
            y < 0.5, np.where(x < 0.5, 0.09, 0.42), np.where(x < 0.5, 0.36, 0.85)
        )
        cloth = np.asarray(
            Image.open(art / "ripstop.png").convert("RGB").resize((W, H))
        ).astype("f")
        cloth = (
            cloth * (1 - soil[:, :, None] * 0.47)
            + soil[:, :, None] * [29, 23, 16]
            + dust[:, :, None] * [14, 12, 9]
        )
        rgb[:1024, :1024] *= [0.73, 0.755, 0.735]
        rgb = np.concatenate((rgb, cloth * [0.73, 0.735, 0.675]), axis=1)
        gloss = np.hstack((gloss, 0.13 - 0.08 * soil))
        l = rgb.mean(2)
    if i == 0:
        # Keep hardware and skin while toning the baked contrast on exposed fabric.
        pattern = np.asarray(
            Image.open(art / "ripstop.png").convert("RGB").resize((W, H))
        ).astype("f")
        mask = (
            (y < 0.298)
            | ((y < 0.402) & (x < 0.52))
            | ((y > 0.658) & (y < 0.817) & (x < 0.77))
            | ((x > 0.30) & (x < 0.764) & (y > 0.815))
        )
        fade = cv2.GaussianBlur(mask.astype("f"), (0, 0), 7)[:, :, None]
        rgb = rgb * 0.82 + [5, 6, 4]
        rgb = rgb * (1 - 0.45 * fade) + pattern * 0.45 * fade * np.clip(
            l[:, :, None] / 126, 0.25, 0.93
        )
        l = rgb.mean(2)
    height = cv2.GaussianBlur(l, (0, 0), 1.1)
    dy, dx = np.gradient(height)
    k = 0.009 if i == 2 else 0.019
    inv = 1 / np.sqrt(1 + k * k * (dx * dx + dy * dy))
    bump = np.dstack(
        (gloss, 0.5 + 0.5 * inv, 0.5 - 0.5 * k * dy * inv, 0.5 - 0.5 * k * dx * inv)
    )
    for suffix, data in [("", rgb), ("_bump", bump * 255)]:
        im = Image.fromarray(np.clip(data, 0, 255).astype("uint8")).convert("RGBA")
        im.save(
            tex / ("act_ryukzak_971" + str(i) + suffix + ".dds"), pixel_format="DXT5"
        )


for f in archive("textures"):
    for i, name in enumerate(names):
        if f.path == "/textures/act/act_" + name + ".dds":
            material(i, Image.open(BytesIO(f.read_bytes())))

root = dict(
    chunks(
        next(
            f for f in archive("meshes") if f.path == "/meshes/actors/unic/npc_wolf.ogf"
        ).read_bytes()
    )
)
kids = dict(chunks(root[9]))


def label(i):
    return b"act\\act_ryukzak_971" + str(i).encode() + b"\0models\\model\0"


def header(a):
    lo = a.min(0)
    hi = a.max(0)
    return st.pack(
        "<BBH10f", 4, 5, 0, *lo, *hi, *((lo + hi) / 2), np.linalg.norm(hi - lo) / 2
    )


def leaf(i, v, t, kind):
    assert len(v) < 65536 and len(t) < 65536 and t.min() >= 0 and t.max() < len(v)
    print(i, len(v), len(t))
    kids[i] = mk(
        {
            1: header(v[:, 1:4] if kind == 0x240E3300 else v[:, :3]),
            2: label([0, 1, 2, 1, 2][i]),
            3: st.pack("II", kind, len(v)) + v.tobytes(),
            4: st.pack("I", t.size) + t.astype("<u2").tobytes(),
        }
    )


for i in (0, 2):
    m = dict(chunks(kids[i]))
    a = np.frombuffer(m[3][8:], "<f4").reshape(-1, 16).copy()
    assert 11 not in a.view("u2")[:, :2]
    a[:, 14] += 32 + i * 4
    off, count, _ = st.unpack_from("IHH", m[6], 20)
    t = np.frombuffer(m[4][4:], "<u2")[off : off + 3 * count].reshape(-1, 3).astype(int)
    if i == 2:
        # Short tapered clumps rooted directly in scalp triangles.
        for tri in a[t]:
            p = tri[:, 1:4]
            if p[:, 1].min() < 1.751 or (
                p[:, 2].min() < -0.055 and p[:, 1].min() < 1.793
            ):
                continue
            n = tri[:, 4:7].mean(0)
            area = np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0])) * 0.5
            for _ in range(round(area * 81000)):
                q = rng.dirichlet([1] * 3) @ p
                side = np.cross(n, [0, 0, 1]) * 0.0013
                tip = q + 0.004 * n + [rng.uniform(-0.003, 0.002), -0.005, 0.007]
                face(
                    13,
                    [q - side - 0.001 * n, q + side - 0.001 * n, tip],
                    n,
                    [[0.21, 0.15], [0.24, 0.15], [0.22, 0.23]],
                )
        m[2] = label(2)
        m[3] = m[3][:8] + a.tobytes()
        kids[i] = mk(m)
        break
    # Split all edges together to avoid T junctions. Interpolate 2W influences.
    for _ in range(2):
        edges, idx = np.unique(
            np.sort(t[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)),
            axis=0,
            return_inverse=True,
        )
        mid = a[edges].mean(1)
        ids = a.view("u2")[:, :2][edges].reshape(-1, 4)
        w = a[edges, 13]
        weights = np.stack([1 - w, w], 2).reshape(-1, 4)
        totals = np.zeros((len(mid), 45), "f")
        np.add.at(totals, (np.arange(len(mid))[:, None], ids), weights)
        pair = np.argsort(totals)[:, -2:]
        mid.view("u2")[:, :2] = pair
        vals = np.take_along_axis(totals, pair, axis=1)
        mid[:, 13] = vals[:, 1] / vals.sum(1)
        mid[:, 4:7] /= np.maximum(0.01, np.linalg.norm(mid[:, 4:7], axis=1)[:, None])
        d, e, f = idx.reshape(-1, 3).T + len(a)
        u, v, w = t.T
        t = (
            np.array([[u, d, f], [v, e, d], [w, f, e], [d, e, f]])
            .transpose(0, 2, 1)
            .reshape(-1, 3)
        )
        a = np.vstack([a, mid])
    with np.load(art / "drape.npz") as cache:
        pack, clothing = wolf_sew.build(a, cache)
    leaf(1, *pack, 0x240E3300)
    leaf(i, a, t, st.unpack_from("I", m[3])[0])

# Radio body, antenna, controls and folded magazine carriers.
block(10, [0.119, 1.39, -0.199], [0.061, 0.116, 0.042], 0.007)
beam(10, [0.137, 1.443, -0.193], [0.147, 1.59, -0.143], 0.006, sides=10)
for x in [0.103, 0.122]:
    beam(10, [x, 1.444, -0.20], [x, 1.458, -0.20], 0.012, sides=10)
for j in range(8):
    block(10, [0.119, 1.392 + j * 0.005, -0.221], [0.043, 0.0025, 0.004])
block(10, [0.119, 1.366, -0.222], [0.061, 0.016, 0.006])
for x in [-0.108, -0.036, 0.036, 0.108]:
    rings = []
    for y, w, d in [
        (1.175, 0.025, 0.019),
        (1.182, 0.033, 0.026),
        (1.216, 0.034, 0.029),
        (1.264, 0.033, 0.028),
        (1.30, 0.032, 0.025),
        (1.31, 0.026, 0.02),
    ]:
        rings.append(
            np.array(
                [
                    [
                        x + w * np.sign(np.cos(t)) * abs(np.cos(t)) ** 0.45,
                        y,
                        -0.196 + d * np.sign(np.sin(t)) * abs(np.sin(t)) ** 0.45,
                    ]
                    for t in np.arange(16) * np.pi / 8
                ]
            )
        )
    for low, high in pairwise(rings):
        for j in range(16):
            face(
                11,
                [low[j - 1], low[j], high[j], high[j - 1]],
                low[j] - [x, low[j, 1], -0.164],
            )
    face(11, rings[0], [0, -1, 0])
    face(11, rings[-1], [0, 1, 0])
    # Wrap the cloth over the full pocket lip and round off the tab.
    flap = []
    for y, z, width in [
        (1.252, -0.234, 0.025),
        (1.258, -0.235, 0.032),
        (1.29, -0.231, 0.034),
        (1.307, -0.226, 0.034),
        (1.316, -0.211, 0.032),
        (1.314, -0.18, 0.03),
    ]:
        flap.append(
            [
                [x + u * width, y + 0.004 * u * u, z + 0.007 * u * u]
                for u in np.linspace(-1, 1, 9)
            ]
        )
    for low, high in pairwise(flap):
        for a, b, c, d in zip(low[:-1], low[1:], high[1:], high[:-1]):
            face(11, [a, b, c, d], [0, 0.4, -1])
    for a, b in pairwise(flap[0]):
        beam(11, a, b, 0.002, sides=5)
    block(11, [x, 1.232, -0.227], [0.017, 0.056, 0.008])
    block(11, [x, 1.225, -0.233], [0.022, 0.014, 0.006])


def equipment(index, bones, suit=None):
    vertices = []
    triangles = []
    for bone in bones:
        vs, ts = M[bone]
        triangles.extend(np.array(ts) + len(vertices))
        for row in vs:
            p, n, uv = row[:3], row[3:6], row[6:]
            tangent = np.cross(n, np.eye(3)[abs(n).argmin()])
            tangent /= np.linalg.norm(tangent)
            if bone != 13:
                x, y, z = p
                if bone == 11:
                    cx = round((x - 0.036) / 0.072) * 0.072 + 0.036
                    uv = [0.105 + (x - cx) * 1.65 + cx * 0.25, 0.083 + (1.31 - y) * 1.8]
                    if z < -0.231 and y < 1.241:
                        uv = [0.38 + (x - cx) * 1.6, 0.62 + (1.235 - y) * 1.6]
                    elif z < -0.227 and y < 1.251:
                        uv = [0.124 + (x - cx), 0.64 + (1.235 - y)]
                else:
                    uv = [0.417 + (x - 0.119) * 0.95, 0.73 + (1.39 - y) * 0.99]
                    if z < -0.222 or y > 1.449:
                        uv = [0.105 + x * 0.3, 0.68 + (1.4 - y) * 0.70]
            vertices.append(
                [
                    *p,
                    *n,
                    *tangent,
                    *np.cross(n, tangent),
                    uv[0] + (48 if bone == 13 else 44),
                    uv[1],
                    0,
                ]
            )
            vertices[-1][-1] = st.unpack("f", st.pack("I", bone))[0]
    v = np.array(vertices, "<f4")
    f = np.array(triangles)
    if suit is None:
        leaf(index, v, f, 0x12071980)
        return
    # Keep 16-bit bone face indices and the original five draw groups.
    cloth, idx = suit
    gear = np.zeros((len(v), 16), "<f4")
    gear[:, 1:13] = v[:, :12]
    gear[:, 14:] = v[:, 12:14]
    gear.view("u2")[:, :2] = v.view("u4")[:, 14:15]
    leaf(index, np.vstack([cloth, gear]), np.vstack([idx, f + len(cloth)]), 0x240E3300)


equipment(3, [10, 11], clothing)
equipment(4, [13])
root[9] = mk(kids)
bounds = np.array([st.unpack_from("<6f", dict(chunks(d))[1], 4) for d in kids.values()])
root[1] = root[1][:4] + header(bounds.reshape(-1, 3))[4:]
path = out / "meshes/actors/unic/npc_wolf.ogf"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_bytes(mk(root))


# Explicit R4 associations, including dimensions for texture streaming.
for i in range(3):
    stem = "act_ryukzak_971" + str(i)
    meta = {
        2064: st.pack("H", 18),
        2067: st.pack("I", 1),
        2066: st.pack(
            "8I", 0, 1, 0, 0, 0, 14, 4096 if i == 1 else 2048, 1024 if i == 2 else 2048
        ),
        2068: bytes(4),
        2069: b"\0" + st.pack("f", 1),
        2070: st.pack("If", 0, 0.69),
        2071: st.pack("fI", 0.05, 2) + ("act\\" + stem + "_bump").encode() + b"\0",
        2072: b"\0",
        2073: b"\0",
    }
    (tex / (stem + ".thm")).write_bytes(mk(meta))
