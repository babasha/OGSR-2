"""Generate HDI1 index sidecars for rigid OGF models. See HD-Static-Decor.md.
Build lod_decode.cpp with C++20. The local meshoptimizer shared library must
export meshopt_simplifyWithAttributes. No asset or package is downloaded.
"""
import argparse
import csv
import ctypes as ct
import json
from pathlib import Path
import struct
import subprocess
import tempfile
import zlib

import numpy as np
from PIL import Image, ImageDraw


def decode(exe, source):
    with tempfile.TemporaryDirectory() as tmp:
        dump = Path(tmp)/'mesh'
        subprocess.run([exe, source, dump], check=True)
        blob = dump.read_bytes()
    parts = []
    offset = 0
    while offset < len(blob):
        nv, ni = struct.unpack_from('<II', blob, offset)
        offset += 8
        raw = np.frombuffer(blob, '<u4', nv*8, offset).reshape(-1, 8)
        offset += nv*32
        xyz = raw[:, :3].view('<f4').copy()
        uv = raw[:, 6].copy().view('<i2').reshape(-1, 2)
        frac = (raw[:, 4:6] >> 24)/255.
        norm = raw[:, 3].copy().view('u1').reshape(-1, 4)[:, 2::-1]/127.5-1
        attrs = np.column_stack(((uv+frac)/1024, norm)).astype('f4')
        indices = np.frombuffer(blob, '<u2', ni, offset).astype('u4')
        offset += ni*2
        parts.append((xyz, attrs, indices))
    return parts


def library(path):
    dll = ct.CDLL(str(path.resolve()))
    fn = dll.meshopt_simplifyWithAttributes
    p, n = ct.c_void_p, ct.c_size_t
    fn.argtypes = [p,p,n,p,n,n,p,n,p,n,p,n,ct.c_float,ct.c_uint,p]
    fn.restype = n
    return fn


def locks(parts):
    # Pin shared material boundaries, six extrema and all floor contacts.
    owners = {}
    for i, (xyz, _, _) in enumerate(parts):
        for pos in xyz:
            k = pos.tobytes()
            if owners.setdefault(k, i) != i:
                owners[k] = -1
    floor = min(x[:,1].min() for x,_,_ in parts)
    result = []
    for xyz, _, _ in parts:
        lock = np.array([owners[p.tobytes()] < 0 for p in xyz], 'u1')
        lock[xyz[:,1] <= floor + .0001] = 1
        lock[xyz.argmin(0)] = lock[xyz.argmax(0)] = 1
        result.append(lock)
    return result


def simplify(fn, part, lock, count, tolerance):
    xyz, attrs, src = part
    if count*3 >= len(src):
        return src, 0.
    # Merge exact wedges only. Keep vertex ids in the original sky/UV stream.
    _, ids, inv = np.unique(np.column_stack((xyz, attrs)), axis=0,
                            return_index=True, return_inverse=True)
    pos, uvn, fixed = xyz[ids], attrs[ids], lock[ids]
    faces = inv.reshape(-1)[src].astype('u4')
    dst = np.empty_like(faces)
    weights = np.array([.1,.1,.015,.015,.015], 'f4')
    err = ct.c_float()
    ptr = lambda x:x.ctypes.data
    # ErrorAbsolute, no permissive seam collapse.
    n = fn(ptr(dst), ptr(faces), faces.size, ptr(pos), len(pos), 12, ptr(uvn),
           20, ptr(weights), 5, ptr(fixed), 3*max(1,count), tolerance, 4, ct.byref(err))
    if not n or n >= len(src):
        return src, 0.
    result = ids[dst[:n]].astype('u4')
    used = xyz[result]
    if not (np.array_equal(used.min(0), xyz[src].min(0)) and
            np.array_equal(used.max(0), xyz[src].max(0))):
        return src, 0.
    return result, err.value


def silhouettes(parts, lists, width=512):
    allpts = np.concatenate([x for x,_,_ in parts])
    span = np.linalg.norm(np.ptp(allpts,axis=0))
    scale = (width-4)/span
    projections = []
    for axes in ((0,1),(0,2),(2,1)):
        mask = Image.new('1',(width,width))
        draw = ImageDraw.Draw(mask)
        for (xyz,_,_), ids in zip(parts,lists):
            xy = np.rint((xyz-allpts.min(0))*scale+1).astype(int)[:,axes]
            for tri in xy[ids].reshape(-1,6).tolist():
                draw.polygon(tri,fill=1)
        projections.append(np.asarray(mask))
    return np.stack(projections)


def encode(source, parts, levels, pixels):
    if not 1 <= len(levels)+1 == len(pixels) <= 4 or pixels[-1] < 0 or not all(
            x > y for x,y in zip(pixels,pixels[1:])):
        raise ValueError('expected one decreasing pixel threshold per level')
    out = bytearray(struct.pack('<4sIII4f',b'HDI1',zlib.crc32(source),len(parts),
                                len(pixels),*(pixels+[0.]*(4-len(pixels)))))
    for i, (xyz,_,idx) in enumerate(parts):
        out += struct.pack('<II',len(xyz),len(idx))
        for lod in levels:
            ids = lod[i]
            if not len(ids) or len(ids)%3 or len(ids)>len(idx) or ids.max()>=len(xyz):
                raise ValueError('invalid indices')
            out += struct.pack('<I',len(ids))+ids.astype('<u2').tobytes()
    return out+struct.pack('<I',zlib.crc32(out))


def worth_saving(previous, triangles, fraction):
    if not 0 <= fraction < 1:
        raise ValueError('min_saving must be in [0, 1)')
    return 0 < triangles < previous and previous-triangles >= previous*fraction


def build(fn, parts, config):
    full = [ids for _,_,ids in parts]
    total = sum(map(len,full))//3
    scale = float(np.linalg.norm(np.ptp(np.concatenate([x for x,_,_ in parts]),axis=0)))
    if not np.isfinite(scale) or not scale>0:
        raise ValueError('empty bounds')
    # Data can override policy for unusually thin or prominent shapes.
    thresholds = config.get('steps',[[539,3000],[231,800],[108,150]] if scale>=.65
                            else [[160,400],[64,100]] if scale>=.25 else [[80,120]])
    last = config.get('hide_px',0 if scale>=.65 else 8)
    levels, bounds, metrics = [], [], []
    orig = silhouettes(parts,full)
    locked = locks(parts)
    previous = total
    for px,budget in thresholds:
        if previous <= budget:
            continue
        for factor in (1.,.5,.25,.125):
            errors = []
            lod = []
            for i,part in enumerate(parts):
                n = round(len(part[2])/3*budget/total)
                ids,err = simplify(fn,part,locked[i],n,factor*config.get('error_px',2.)*scale/px)
                errors.append(err)
                lod.append(ids)
            triangles = sum(map(len,lod))//3
            if not worth_saving(previous, triangles, config.get('min_saving', .25)):
                break
            proj = silhouettes(parts,lod)
            diff = np.count_nonzero(orig^proj,axis=(1,2))
            mismatch = (diff/np.maximum(1,orig.sum(axis=(1,2)))).max()
            if mismatch <= config.get('silhouette_fraction',.025):
                break
        else:
            continue
        if not worth_saving(previous, triangles, config.get('min_saving', .25)):
            continue
        previous = triangles
        levels.append(lod)
        bounds.append(px)
        metrics.append([triangles,px,100*max(errors),px*max(errors)/scale,100*mismatch])
    return levels,bounds+[last],[[total,0,0,0,0]]+metrics


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for name in ('decoder','simplifier','root','recipe','out'):
        ap.add_argument(name,type=Path)
    args=ap.parse_args()
    fn=library(args.simplifier)
    args.out.mkdir(parents=True,exist_ok=True)
    with (args.out/'lods.csv').open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow('asset level triangles enter_px metric_cm metric_px silhouette_xor_pct'.split())
        models=json.loads(args.recipe.read_text())
        defaults=models.pop('$defaults', {})
        for name,options in models.items():
            cfg={**defaults, **options}
            src=args.root/(name+'.ogf')
            parts=decode(args.decoder,src)
            levels,px,metrics=build(fn,parts,cfg)
            for level,row in enumerate(metrics):
                writer.writerow([name,level,*row])
            dest=args.out/(name+'.hdlod')
            dest.parent.mkdir(parents=True,exist_ok=True)
            dest.write_bytes(encode(src.read_bytes(),parts,levels,px))
            print(name,[r[0] for r in metrics],px)


if __name__=='__main__':
    main()
