"""Compile local face selections from level/level.geom. Read-only inputs.
Use --inspect for triangle bounds and shader names, then pass a JSON recipe.
"""
import argparse
import json
import struct
from pathlib import Path

import numpy as np

from level_geometry import chunks, pools


def leaves(level):
    root = dict(chunks(memoryview((level / 'level').read_bytes())))
    shaders = bytes(root[2][4:]).decode('cp1251').split('\0')
    geom = dict(chunks(memoryview((level / 'level.geom').read_bytes())))
    vb, ib = pools(geom[9], True), pools(geom[10], False)
    for ordinal, vis in chunks(root[3]):
        node = dict(chunks(vis))
        if 21 not in node or node[1][1] != 0:
            continue
        shader = shaders[struct.unpack_from('<H', node[1], 2)[0]].partition('/')[2].split(',')
        if len(shader) < 3 or not shader[2].startswith('lmap'):
            continue
        vi, base, size, ii, start, count = struct.unpack('<6I', node[21])
        stride, pool = vb[vi]
        if stride != 32 or not count or count % 3:
            continue
        raw = pool[base*32:(base+size)*32]
        ix = ib[ii][1][start*2:(start+count)*2]
        xyz = np.ndarray((size, 3), '<f4', raw, strides=(32, 4))
        idx = np.frombuffer(ix, '<u2').reshape(-1, 3)
        yield ordinal, [shader[0],shader[2]], raw, ix, xyz, idx


def select(level, regions):
    for ordinal, names, raw, ix, xyz, idx in leaves(level):
        lo, hi = xyz.min(0), xyz.max(0)
        chosen = set()
        for r in regions:
            if any(key in r and r[key] != value for key, value in zip(('texture','lightmap'), names)):
                continue
            if np.any(hi < r['min']) or np.any(lo > r['max']):
                continue
            tris = xyz[idx].astype(float)
            c = tris.mean(1)
            ok = ((c >= r['min']) & (c <= r['max'])).all(1)
            if 'normal' in r:
                n = np.cross(tris[:,1]-tris[:,0], tris[:,2]-tris[:,0])
                ok &= (n @ r['normal']) > r.get('cosine', .98) * np.linalg.norm(n, axis=1)
            chosen.update(np.where(ok)[0].tolist())
        if chosen:
            yield ordinal, names, raw, ix, xyz, idx, sorted(chosen)


def inspect(level, regions):
    for k, names, _, _, xyz, idx, ids in select(level, regions):
        pts = xyz[idx[ids]].reshape(-1,3)
        print(k, *names, f'{len(ids)}/{len(idx)}', *np.round(pts.min(0),3), *np.round(pts.max(0),3))

def digest(*blocks):
    h = 14695981039346656037
    for block in blocks:
        for b in block:
            h = ((h ^ b) * 1099511628211) & ((1 << 64)-1)
    return h


def crown(raw, tri, lift):
    # Preserve every border segment exactly. Only the new interior point
    # moves along the geometric normal, including on inclined surfaces.
    rows = [struct.unpack_from('<3f12B4h', raw, int(i)*32) for i in tri]
    avg = np.mean(rows, axis=0)
    a,b,c = [np.array(row[:3]) for row in rows]
    n = np.cross(b-a,c-a)
    length = np.linalg.norm(n)
    if length < 1e-8:
        raise ValueError('degenerate face')
    avg[:3] += n/length*lift
    for j in range(2):
        f = 10 + 4*j
        q = round(avg[15+j]*255 + avg[f])
        avg[15+j], avg[f] = divmod(q,255)
    return struct.pack('<3f12B4h', *avg[:3], *map(round, avg[3:]))


def compile_mask(level, recipe, directory=Path(".")):
    pieces = list(select(level, recipe['regions']))
    if not pieces:
        raise ValueError('empty mask')
    if 'inserts' in recipe:
        from insert_geometry import compile_inserts
        return compile_inserts(pieces, recipe['inserts'], directory, digest)
    external = recipe.get('external_mesh', False)
    if external and len(pieces) != 1:
        raise ValueError('external lightmap projection requires one donor')
    blob = bytearray(struct.pack('<4sII', b'HDM1', len(pieces), int(external)))
    for _, (texture,lightmap), raw, ix, xyz, idx, ids in pieces:
        key = (texture.lower()+'\0'+lightmap.lower()+'\0').encode('ascii')
        blob.extend(struct.pack('<QIII', digest(key,raw,ix),len(xyz),len(idx),len(ids)))
        for j in ids:
            vertex = crown(raw, idx[j], recipe.get('lift_mm',0)*.001)
            blob.extend(struct.pack('<I', j))
            if not external:
                blob.extend(vertex)
        print(texture,lightmap,len(ids),'of',len(idx),'triangles')
    return blob + struct.pack('<Q',digest(blob))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('level',type=Path)
    parser.add_argument('recipe',type=Path)
    parser.add_argument('output',type=Path,nargs='?')
    parser.add_argument('--inspect',action='store_true')
    parser.add_argument('--merge',type=Path,action='append',default=[],
                        help='additional OGF recipes for the same output mask')
    args = parser.parse_args()
    recipe = json.loads(args.recipe.read_text(encoding='utf8'))
    for path in args.merge:
        other = json.loads(path.read_text(encoding='utf8'))
        if not other.get('inserts') or not recipe.get('inserts'):
            raise ValueError('merge requires OGF insert recipes')
        for item in other['inserts']:
            item['ogf'] = str((path.parent/item['ogf']).resolve())
        recipe['regions'].extend(other['regions'])
        recipe['inserts'].extend(other['inserts'])
    if args.inspect:
        inspect(args.level, recipe['regions'])
    else:
        if not args.output or args.output.suffix != '.hdmask':
            parser.error('provide a new .hdmask output')
        payload = compile_mask(args.level,recipe,args.recipe.parent)
        with args.output.open('xb') as f:
            f.write(payload)
