"""Category-driven rigid proxy operations. The bundle description owns all asset choices.

Build meshoptimizer as a DLL with meshopt_simplify exported (MSVC example):
cl /LD /O2 /EHsc /MD src/simplifier.cpp src/allocator.cpp /Fesimplify.dll /link /EXPORT:meshopt_simplify
"""
import ctypes as ct
from pathlib import Path
import struct

import numpy as np

from level_geometry import chunks


def pack(parts):
    return b"".join(struct.pack("<II", key, len(value)) + value for key, value in parts)



def silhouette(parts, reduced, size=512):
    """Compare three orthographic occupancy masks including gaps and handles."""
    from PIL import Image, ImageDraw
    masks = []
    vertices = np.concatenate([xyz for xyz, _, _ in parts])
    low = vertices.min(0)
    scale = (size - 2) / np.maximum(np.ptp(vertices, axis=0), .00001)
    for axes in ((0, 1), (0, 2), (2, 1)):
        image = Image.new("1", (size, size))
        draw = ImageDraw.Draw(image)
        for xyz, full, lod in parts:
            xy = ((xyz - low) * scale + .5).astype(int)[:, axes]
            faces = xy[(lod if reduced else full)].reshape(-1, 6)
            for face in faces.tolist():
                draw.polygon(face, fill=1)
        masks.append(np.asarray(image))
    return np.stack(masks)


def restore_corners(source, proxy_bytes):
    """Recover discontinuous 1W attributes after position-only simplification.

    The hit barycentrics must interpolate attributes from one face, not the
    first UV at each welded position. Preserve every proxy position and index
    triplet's order. A vertex can split again without changing the BLAS.
    """
    full = dict(chunks(dict(chunks(source))[9]))
    root = dict(chunks(proxy_bytes))
    children = []
    for key, payload in chunks(root[9]):
        raw = dict(chunks(full[key]))
        part = dict(chunks(payload))
        if raw[2] != part[2]:
            raise ValueError("proxy material mismatch")
        src = np.frombuffer(raw[3], '<f4', offset=8).reshape(-1, 15)
        dst = np.frombuffer(part[3], '<f4', offset=8).reshape(-1, 15)
        ix = np.frombuffer(part[4], '<u2', offset=4).reshape(-1, 3)
        incident = {}
        for j, point in enumerate(src[:, :3].round(5)):
            incident.setdefault(tuple(point), []).append(j)
        records, indices = {}, []
        for face in ix:
            a,b,c = dst[face,:3]
            normal = np.cross(b-a,c-a)
            corners = []
            for j in face:
                matches = incident[tuple(dst[j,:3].round(5))]
                best = max(matches, key=lambda k: abs(src[k,3:6] @ normal))
                corners.append(best)
            uv = src[corners,12:14]
            # A seam can have several charts even with identical normals.
            # Do not collapse the simplifier's valid UVs on a tie.
            collapsed = abs(np.linalg.det(uv[1:]-uv[0])) < 1e-10
            for j, best in zip(face, corners):
                record = dst[j].tobytes() if collapsed else dst[j,:3].tobytes()+src[best,3:].tobytes()
                indices.append(records.setdefault(record,len(records)))
        if len(records)>65535:
            raise ValueError("proxy exceeds uint16 after restoring seams")
        part[3] = bytes(raw[3][:4])+struct.pack('<I',len(records))+b''.join(records)
        part[4] = struct.pack('<I',len(indices))+np.asarray(indices,'<u2').tobytes()
        children.append((key, pack(part.items())))
    root[9] = pack(children)
    return pack(root.items())


def proxy(src, dst, simplify, ratio, *, weld=False, error_limit=.015, lock=False, restore=True):
    if ratio == 1.:
        # Preserve all creases, shared positions and UV seams on thin slats.
        data = src.read_bytes()
        count = sum(len(dict(chunks(part))[4][4:]) // 6 for _, part in chunks(dict(chunks(data))[9]))
        dst.write_bytes(data)
        print(f"{src.stem},{count},{count},0.000,1,1,1")
        return
    root = dict(chunks(src.read_bytes()))
    children = []
    before = after = 0
    drift = 0.
    projections = []
    for key, payload in chunks(root[9]):
        part = dict(chunks(payload))
        fmt, count = struct.unpack_from('<II', part[3])
        if fmt != 302455168 or len(part[3]) != count * 60 + 8:
            raise ValueError("Expected model-space 1W")
        records = np.frombuffer(part[3], 'u1', offset=8).reshape(count, 60)
        pos = records.view('<f4')[:, :3].copy()
        idx = np.frombuffer(part[4], '<u2', offset=4).astype('u4')
        before += idx.size // 3
        # Disconnected triangle/quad islands are common in the cloth export.
        # Weld within one material for the proxy, never across components at a gap.
        if weld:
            _, first, inv = np.unique(pos.round(5), axis=0, return_index=True, return_inverse=True)
            idx = inv[idx].astype("u4")
            pos = pos[first].copy()
            records = records[first]
            count = len(first)
        out = np.empty_like(idx)
        # Meshoptimizer keeps source vertices, including UV and bone indices.
        # Avoid pruning isolated components such as handles and chair legs.
        error = ct.c_float()
        n = simplify(out.ctypes.data, idx.ctypes.data, idx.size, pos.ctypes.data, count,
                     pos.strides[0], max(12, int(idx.size*ratio)//3*3), error_limit, int(lock), ct.byref(error))
        if not n or n % 3:
            raise ValueError("Proxy lost an entire material")
        projections.append((pos, idx, out[:n]))
        used, mapping = np.unique(out[:n], return_inverse=True)
        for fn in (np.min, np.max):
            drift = max(drift, float(np.max(np.abs(fn(pos, axis=0) - fn(pos[used], axis=0)))))
        part[3] = struct.pack('<II', fmt, len(used)) + records[used].tobytes()
        part[4] = struct.pack('<I', n) + mapping.astype('<u2').tobytes()
        children.append((key, pack(part.items())))
        after += n // 3
    if drift > .015:
        raise ValueError(f"{src} bounds changed by {drift} m")
    root[9] = pack(children)
    result = pack(root.items())
    dst.write_bytes(restore_corners(src.read_bytes(), result) if restore else result)
    full = silhouette(projections, False)
    lod = silhouette(projections, True)
    iou = (full & lod).sum((1, 2)) / (full | lod).sum((1, 2))
    print(f"{src.stem},{before},{after},{drift*1000:.3f}," + ",".join(f"{x:.4f}" for x in iou))


def library(path):
    fn = ct.CDLL(str(Path(path).resolve())).meshopt_simplify
    size, ptr = ct.c_size_t, ct.c_void_p
    fn.restype = size
    fn.argtypes = [ptr, ptr, size, ptr, size, size, size, ct.c_float, ct.c_uint, ptr]
    return fn


def subset(source, indices):
    root = dict(chunks(source))
    nodes = dict(chunks(root[9]))
    if not indices or len(indices) != len(set(indices)):
        raise ValueError("expected unique material parts")
    root[9] = pack(enumerate(nodes[i] for i in indices))
    return pack(root.items())
