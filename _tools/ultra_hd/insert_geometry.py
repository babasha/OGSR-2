"""HDM2. Project static OGF triangles onto a donor chart, split both sides
offline. OGF local XY are chart coordinates, +Z points out of the surface.
Use Shapely >= 2.1 (constrained Delaunay preserves boundary subdivisions).
"""
import struct
from collections import defaultdict, Counter
import numpy as np
import shapely as sh
from level_geometry import chunks

V = struct.Struct('<3f12B4h')


def triangles(shape):
    for poly in sh.constrained_delaunay_triangles(shape).geoms:
        if poly.area > 1e-12:
            yield np.array(poly.exterior.coords[:3])


def ogf(data):
    node = dict(chunks(data))
    if 9 in node:
        for _, child in chunks(node[9]):
            yield from ogf(child)
        return
    fmt, n = struct.unpack_from('<II', node[3])
    if fmt != 0x112:
        raise ValueError('insert must be static OGF XYZ/N/UV (FVF 0x112)')
    points = np.frombuffer(node[3], '<f4', offset=8).reshape(n, 8).astype(float)
    ix = np.frombuffer(node[4], '<u2', offset=4).reshape(-1, 3)
    texture = bytes(node[2]).split(b'\0')[0].decode('ascii').lower()
    for face in points[ix]:
        yield texture, face


def bary(tri, p):
    u, v = np.linalg.solve((tri[1:] - tri[0]).T, p-tri[0])
    return np.array([1-u-v, u, v])


def packed(base, p, uv=None, frame=None):
    values = base.copy()
    values[:3] = p
    if frame is not None:
        for i, axis in enumerate(frame):
            values[3+4*i:6+4*i] = np.clip((axis[::-1]+1)*127.5, 0, 255)
    for j in range(2):
        f = 10+4*j
        q = (values[15+j]+values[f]/255 if uv is None else 1024*uv[j])
        values[15+j], values[f] = divmod(round(q*255), 255)
    return V.pack(*p, *map(round, values[3:]))


def unit(v):
    length = np.linalg.norm(v)
    if length < 1e-12:
        raise ValueError('degenerate basis')
    return v / length


def chart(item, directory):
    n = unit(np.array(item['normal'], float))
    # X-Ray: +X right, +Y up, visible front faces the viewer (-Z).
    # The chart has determinant -1. Texture V increases down, so an
    # unmirrored XYZ/N/UV export still has dot(cross(T,B),N) > 0.
    y = unit(np.cross(item['right'], n))
    axes = np.array([np.cross(n, y), y, n])
    origin = np.array(item['origin'])
    faces = list(ogf((directory/item['ogf']).read_bytes()))
    shapes = [sh.Polygon(f[:, :2]) for _,f in faces]
    if not shapes or any(p.area < 1.e-12 for p in shapes):
        raise ValueError('empty or edge-on insert face')
    area = sh.union_all(shapes)
    if abs(area.area - sum(p.area for p in shapes)) > 1.e-7:
        raise ValueError('overlapping OGF faces in projection')
    for _,f in faces:
        for p in f:
            if abs(p[2]) > 1e-6 and area.boundary.distance(sh.Point(p[:2])) < 1e-8:
                raise ValueError('open insert perimeter')
    return origin, axes, area, sh.STRtree(shapes), faces


def split(rows, charts, weld, inherit=(), planar=()):
    # A donor may receive a union of disjoint inserts, even in different frames.
    xyz = rows[:,:3]
    n = unit(np.cross(xyz[1]-xyz[0],xyz[2]-xyz[0]))
    common = np.array([unit(xyz[1]-xyz[0]), np.cross(n,unit(xyz[1]-xyz[0]))])
    local = (xyz-xyz[0]) @ common.T
    donor = sh.Polygon(local)
    cuts, fragments = [], []
    for k,(origin, axes, area, tree, faces) in enumerate(charts):
        coords = (xyz-origin) @ axes.T
        if max(abs(coords[:,2])) > .001 or n@axes[2] < .999:
            continue
        face = sh.Polygon(coords[:,:2])
        inside = area.intersection(face)
        if inside.area < 1e-11:
            continue
        def convert(points):
            return np.array([bary(coords[:,:2], p) @ local for p in points])
        cut = sh.transform(inside, convert)
        if any(cut.intersection(other).area > 1e-10 for other in cuts):
            raise ValueError('overlapping masks on donor triangle')
        cuts.append(cut)
        for j in sorted(tree.query(face)):
            poly = tree.geometries[j].intersection(face)
            texture, mesh = faces[j]
            for tri in triangles(poly):
                pieces = convert(tri)
                sample = np.array([bary(mesh[:,:2], p) @ mesh for p in tri])
                fragments.append((pieces, texture, sample[:,2,None]*axes[2], sample[:,6:], k))
    if not cuts:
        return
    # Snap intersection roundoff before difference. Keep all collinear nodes.
    remainder = sh.difference(donor, sh.union_all(cuts), grid_size=1e-9)
    fragments.extend((tri,'',np.zeros((3,3)),None,-1) for tri in triangles(remainder))
    for tri,tex,offset,uv,k in fragments:
        weights = np.array([bary(local,p) for p in tri])
        base = weights@rows
        pos = base[:,:3] + offset
        pos = np.array([weld.setdefault(tuple(np.rint(p*1e6)),p.astype('<f4').astype(float)) for p in pos])
        cross = np.cross(pos[1]-pos[0],pos[2]-pos[0])
        if np.linalg.norm(cross)<1e-12:
            continue
        order = [0,1,2] if cross@n>0 else [0,2,1]
        frame = None
        if tex:
            if k in inherit:
                # The diffuse must follow the donor even where the insert rises
                # above it. Reconstruct both sub-texel bytes before solving TBN.
                uv = (base[:, 15:17] + base[:, [10, 14]]/255.)/1024.
            # Float32 clipping can tilt a flat cage by a fraction of a degree.
            # At a shared edge this flips 127/128 when normals are packed,
            # separating adjacent TES vertices even when UVs match.
            normal = charts[k][1][2] if k in planar else unit(cross)*np.sign(cross@n)
            du = np.linalg.solve(uv[1:]-uv[0],pos[1:]-pos[0])
            # Keep winding relative to the donor, not to local XY.
            # Preserve the UV sign when orthogonalizing the bump frame.
            tangent = unit(du[0])
            bitangent = unit(np.cross(normal, tangent))
            if bitangent @ du[1] < 0:
                bitangent = -bitangent
            frame = (normal, tangent, bitangent)
        yield k, tex, [packed(base[i],pos[i],None if uv is None else uv[i],frame) for i in order], sh.Polygon(tri).area


def perimeter(faces):
    """Validate the complete selection, including shared edges across leaves."""
    counts = Counter()
    for face in faces:
        for i, a in enumerate(face):
            b = face[(i+1)%3]
            counts[tuple(sorted((tuple(a),tuple(b))))] += 1
    if any(n>2 for n in counts.values()):
        raise ValueError('non-manifold selection')
    return {edge for edge, n in counts.items() if n == 1}


def compile_inserts(pieces, items, directory, digest):
    charts = [chart(item,directory) for item in items]
    inherit = {k for k, item in enumerate(items) if item.get("inherit_uv", False)}
    planar = {k for k, item in enumerate(items) if item.get('planar_control',False)}
    for k in planar:
        if any(np.any(tri[:,2]!=0) for _,tri in charts[k][4]):
            raise ValueError('control chart must be flat')
    covered = np.zeros(len(items))
    groups = []
    before, after = [], []
    weld = {}
    for _,(tex,lm),raw,ix,xyz,idx,ids in pieces:
        changed = []
        batches = defaultdict(list)
        for j in ids:
            rows = np.array([V.unpack_from(raw,32*int(i)) for i in idx[j]])
            faces = list(split(rows,charts,weld,inherit,planar))
            if not faces:
                continue
            changed.append(j)
            before.append(rows[:,:3])
            for k, texture, vertices, area in faces:
                if k>=0:
                    covered[k]+=area
                after.append([V.unpack(v)[:3] for v in vertices])
                batches[texture].extend(vertices)
        if not changed:
            continue
        key = (tex.lower()+'\0'+lm.lower()+'\0').encode('ascii')
        group = bytearray(struct.pack('<QIII',digest(key,raw,ix),len(xyz),len(idx),len(changed)))
        group.extend(np.array(changed,dtype='<u4').tobytes())
        group.extend(struct.pack('<I',len(batches)))
        for texture, verts in sorted(batches.items()):
            unique = dict.fromkeys(verts)
            lookup = {v:i for i,v in enumerate(unique)}
            if len(unique)+len(xyz)>65535:
                raise ValueError('split asset to fit uint16')
            name = texture.encode('ascii')
            group.extend(struct.pack('<I',len(name))+name+struct.pack('<II',len(unique),len(verts)))
            group.extend(b''.join(unique))
            group.extend(np.array([lookup[v] for v in verts],dtype='<u2').tobytes())
        groups.append(group)
        print(tex,lm,len(changed),'of',len(idx),'->',sum(map(len,batches.values()))//3)
    for item,chart_data,actual in zip(items,charts,covered):
        if not actual or abs(actual-chart_data[2].area)>max(1e-6,actual*1.e-5):
            raise ValueError(f"{item['ogf']} donor coverage {actual} expected {chart_data[2].area}")
    if perimeter(before) != perimeter(after):
        raise ValueError('open seam or T-junction after float32 packing')
    blob = struct.pack('<4sII',b'HDM2',len(groups),0)+b''.join(groups)
    return blob+struct.pack('<Q',digest(blob))
