"""Pack isolated near-grass models as GMS1 meshlets for -street_preview."""
from pathlib import Path
import argparse
import struct
import zlib

import numpy as np

from grass_transport import chunks, load_model


def blade_faces():
    for row in range(7):
        for col in range(2):
            a = row*3+col
            yield (a, a+1, a+4)
            yield (a, a+4, a+3)


BLADE = np.asarray(list(blade_faces()), dtype=np.uint32)


def split(faces, ribbons):
    """Recognize complete, folded 8x3 control nets. Preserve all other triangles."""
    i = 0
    while i < len(faces):
        base = int(faces[i, 0])
        if ribbons and np.array_equal(faces[i:i+28], BLADE+base):
            yield np.arange(base, base+24), None
            i += 28
            continue
        local = {}
        tri = []
        while i < len(faces) and len(tri) < 32:
            face = tuple(map(int, faces[i]))
            if len(local.keys() | set(face)) > 32:
                break
            tri.append(tuple(local.setdefault(k, len(local)) for k in face))
            i += 1
        yield np.array(list(local)), tri


def encode(payload):
    family, _, _, points, faces = load_model(payload)
    y = points[:, 1]
    extent = y.max()-y.min()
    height = (y-y.min()) * (np.float32(1)/extent if extent > .01 else 0.)
    vertices = np.column_stack((points, height)).astype('<f4')
    data = bytearray()
    rows = []
    blades = 0
    for ids, tri in split(faces, family in (0, 1, 4)):
        start = len(data)//4
        data.extend(vertices[ids].tobytes())
        idx = len(data)//4
        if tri is not None:
            data.extend(np.array([a | b << 8 | c << 16 for a,b,c in tri], '<u4').tobytes())
        else:
            blades += 1
        rows.append((start, idx, len(ids), len(tri) if tri else 0))
    if not rows or len(rows) > 65535:
        raise ValueError('meshlet group limit')
    desc = np.array(rows, '<u4')
    desc[:, :2] += 4*len(rows)
    return desc.tobytes()+data, len(rows), blades


def pack(raw, plot):
    px,pz,sx,sz = plot
    if sx <= 0 or sz <= 0:
        raise ValueError("empty plot")
    src = dict(chunks(raw))
    if 0x4733 in src or 0x4732 in src:
        raise ValueError('use original pilot data without transport or mesh chunks')
    # A species may use this path only if every occurrence belongs to the pilot.
    x,z,w,h = struct.unpack_from('<4i', src[0x5848])
    field = np.frombuffer(src[0x5848], 'u1', offset=16).reshape(h*8,w*8,8)
    meta = np.zeros((64, 2), '<u4')
    body = bytearray()
    for i, model in chunks(src[1]):
        if not model.split(b'\0', 2)[1].startswith(b'tuft_species_'):
            continue
        r,c,_ = np.where((field[:,:,4:]==i) & (field[:,:,:4]>0))
        if not len(c):
            continue
        if i>=64 or np.any(c//8+x < px) or np.any(c//8+x >= px+sx) or np.any(r//8+z < pz) or np.any(r//8+z >= pz+sz):
            raise ValueError('pilot species outside plot')
        block, n, blades = encode(model)
        meta[i] = ((16+meta.nbytes+len(body))//4, n)
        body.extend(block)
        # One workgroup per folded blade, or per compact block of other foliage.
    if not body:
        raise ValueError('no pilot models')
    body.extend(bytes(-len(body)%16))
    table = meta.tobytes()+body
    packet = struct.pack('<4I',0x31534d47,zlib.crc32(src[1]),zlib.crc32(src[0x5848]),zlib.crc32(body))+table
    if len(packet)>32<<20:
        raise ValueError('mesh packet too large')
    return raw+struct.pack('<II',0x4733,len(packet))+packet


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('source',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--plot',type=int,nargs=4,required=True)
    args = parser.parse_args()
    if args.output.resolve()==args.source.resolve():
        parser.error('use a separate output')
    raw = args.source.read_bytes()
    result = pack(raw, args.plot)
    args.output.write_bytes(result)
    print(f'Mesh chunk added ({len(result)-len(raw)-8} bytes)')
