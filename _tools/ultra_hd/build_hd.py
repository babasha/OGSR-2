"""Offline HD bundle. Inputs are read-only. Publish to a fresh directory only."""
import argparse
import hashlib
import struct
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import shutil
import numpy as np
from PIL import Image
import grain
import bedding
import refuge_rt
import screen_lods as lod
from hd_geometry import MASK, author, check, discrepancy, limits, model, physics_errors

HERE = Path(__file__).resolve().parent


def safe(root, name):
    path = (root / name.replace("\\","/")).resolve()
    check(path.is_relative_to(root.resolve()), "path outside asset root")
    return path


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_height(root, spec):
    for key in ("tile","damage"):
        layer = spec.get(key)
        if layer is None:
            continue
        check(layer.get("zero")==0 and 0<layer["scale_m"]<=.02,"height zero or metric range")
        a=np.load(safe(root,layer["file"]), allow_pickle=False)
        check(a.ndim==2 and a.size and a.dtype.kind=='f' and np.isfinite(a).all()
              and np.max(abs(a))<=1, "signed height grid")
    check("damage" not in spec or "tile" in spec, "damage requires tile")


def validate_patch_shapes(data, library):
    """HDM2 embeds per-vertex shape data only on opt-in material rows."""
    if data[:4] != b"HDM2":
        return len(data)*16
    textures = {r[1].lower().replace(chr(92), "/")
                for line in library.read_text(encoding="utf8").splitlines()
                if len(r := line.split()) >= 13 and r[12] == "patch_shape"}
    # Charge the serialized VB/IB once and the same per-face reserve as
    # structural OGF. Measure the actual indices, not the recipe count.
    reserve = len(data)

    def word(off):
        check(off + 4 <= len(data)-8, "truncated HDM2 field")
        return struct.unpack_from("<I", data, off)[0]

    cursor = 12
    for _ in range(word(4)):
        cursor += 20 + 4*word(cursor+16)
        count = word(cursor)
        cursor += 4
        for _ in range(count):
            size = word(cursor)
            cursor += 4
            name = data[cursor:cursor+size].decode("ascii").lower().replace(chr(92), "/")
            cursor += size
            nv, ni = word(cursor), word(cursor+4)
            cursor += 8
            check(ni % 3 == 0, "incomplete HDM2 triangle")
            reserve += (ni//3)*264 + 4096
            end = cursor + 32*nv + 2*ni
            check(end <= len(data)-8, "truncated HDM2 mesh")
            if name in textures:
                vertices = np.frombuffer(data, "u1", 32*nv, cursor).reshape(nv, 32)
                check(np.all((vertices[:, 16:19] & 15) == [2, 5, 13]), name+": missing shape signature")
                check(np.any(vertices[:, 20:23] & 15), name+": empty shape channels")
            cursor = end
    check(cursor == len(data)-8, "unexpected HDM2 payload")
    return reserve


def validate_masks(path, library):
    root=dict(refuge_rt.chunks(path.read_bytes()))
    parts=[dict(refuge_rt.chunks(x)) for _,x in refuge_rt.chunks(root[9])] if 9 in root else [root]
    masked=[p[2].split(bytes(1))[0].decode("ascii").replace(chr(92),"/").lower()
            for p in parts if MASK in p]
    if not masked:
        return
    rows=[l.split() for l in library.read_text(encoding="utf8").splitlines()]
    names={r[0] for r in rows if len(r)>=12 and r[0]!="@" and not r[0].startswith("#")}
    aliases={r[1].lower():r[2] for r in rows if len(r)==3 and r[0]=="@"}
    for tex in masked:
        check(aliases.get(tex) in names, f"{path.name}: shape masks require HD material for {tex}")


def validate_pane(key, cfg, row):
    if cfg.get("thin_glass"):
        check(cfg["category"] == "clutter" and row.get("mode", "ADD") == "ADD"
              and not (cfg.get("rt") or cfg.get("blend") or row.get("rt_proxy"))
              and all(str(row.get(k, True)).lower() == "false" for k in ("cast_shadow", "ray_tracing")),
              f"{key}: thin glass requires ADD clutter without shadows or RT")
    elif row.get("mode","ADD")=="ADD":
        check(str(row.get("cast_shadow","true")).lower()=="true",f"{key}: ADD requires shadow casting")


def audit_ogf(path, cfg, warnings):
    """Check 1W authoring data before UV quantization by the engine decoder."""
    root=dict(refuge_rt.chunks(path.read_bytes()))
    parts=[dict(refuge_rt.chunks(x)) for _,x in refuge_rt.chunks(root[9])] if 9 in root else [root]
    panes = [part[2].split(bytes(1))[1].lower() == b"models\\hd_glass" for part in parts]
    check(panes == [True] if cfg.get("thin_glass") else not any(panes),
          f"{path}: expected a single models/hd_glass part only for thin_glass")
    issues=np.zeros(3,dtype=int)
    for part in parts:
        fmt,n=struct.unpack_from("<II",part[3])
        check(fmt in (0x112,0x12071980),"unsupported vertex format")
        v=np.frombuffer(part[3],"<f4",offset=8).reshape(n,-1)
        f=np.frombuffer(part[4],"<u2",offset=4).reshape(-1,3)
        check(len(f)>0 and f.max()<n,"invalid triangle index")
        check(np.isfinite(v[:,:-1] if fmt!=0x112 else v).all(),"non-finite mesh attributes")
        a,b=v[f[:,1]]-v[f[:,0]],v[f[:,2]]-v[f[:,0]]
        issues[0]+=np.count_nonzero(np.linalg.norm(np.cross(a[:,:3],b[:,:3]),axis=1)<1e-10)
        k=6 if fmt==0x112 else 12
        issues[1]+=np.count_nonzero(abs(a[:,k]*b[:,k+1]-a[:,k+1]*b[:,k])<1e-10)
        check(np.max(abs(np.linalg.norm(v[:,3:6],axis=1)-1))<.03,"invalid input normals")
        if fmt!=0x112:
            issues[2]+=np.count_nonzero(abs(np.linalg.det(v[:,3:12].reshape(-1,3,3)))<.5)
    if issues.any():
        check(cfg.get("sha256")==file_hash(path) and cfg.get("legacy_counts")==issues.tolist(),
              f"{path.name}: zero triangles, UV, invalid basis: {issues.tolist()}")
        warnings.append(f"{path.name}: frozen legacy defects (area, UV, basis) {issues.tolist()}")


def validate_source(cfg):
    if not cfg.get("blend"):
        check(cfg.get("sha256"),"legacy import requires an exact approved hash")
    else:
        check(cfg.get("materials"),"no material inputs")
        check(not cfg.get("use_full") or cfg.get("exception"),"full RT needs justification")
    check(not cfg.get("shadow_proxy"),"the current renderer uses the full mesh for shadow passes")


def check_proxy(base, proxy, exception=None):
    check(proxy and proxy<=131072, "missing or invalid proxy")
    check(base<=300 or proxy<=base*.3 or bool(exception), "RT proxy exceeds 30%")


def traced_count(rows, keys):
    # Same default as the level reader. Alpha-tested foliage may be raster-only.
    return sum(str(rows[key].get("ray_tracing", True)).lower() != "false" for key in keys)


def check_budget(usage, cap):
    check(usage<=cap*1_000_000, f"memory limit {usage} bytes exceeds {cap} MB")


def material_warnings(models):
    seen={}
    warnings=[]
    for key,m in models.items():
        for layer in m.get("materials",{}).values():
            texture=layer["texture"]
            similar=seen.setdefault(m["surface"],set())
            if similar and texture not in similar:
                warnings.append(f"{key}: new {texture}, consider {sorted(similar)}")
            similar.add(texture)
        variants=m.get("variants",[])
        if variants:
            check(len(set(variants)) in (2,3) and len(variants)==len(set(variants)),"expected 2 or 3 variants")
            palettes=[{x["texture"] for x in models[k]["materials"].values()} for k in variants]
            check(all(palettes) and all(p==palettes[0] for p in palettes),"variant textures must be shared")
    return warnings


def export_blend(args, cfg, source, out):
    with tempfile.TemporaryDirectory() as temp:
        dump=Path(temp)/"corners.json"
        subprocess.run([args.blender,"--background","--factory-startup","--disable-autoexec",
                        str(source),"--python-exit-code","8","--python",str(HERE/"blender_source.py"),
                        "--",cfg["object"],str(dump)],check=True)
        raw=json.loads(dump.read_text(encoding="utf8"))
        geo,weights=author(raw,cfg)
        for key,tris in raw.items():
            layer=cfg["materials"][key]
            direction=layer.get("grain")
            if direction is not None:
                count=grain.validate_grain(tris,direction,cfg["object"]+"/"+key)
                print(f"{cfg['object']}/{key}: cross-grain 0/{count}")
    write(out,model(geo))
    if cfg.get("height"):
        write(out.with_suffix(".hdweight"),weights)
    return geo


def build(args, dst):
    patch_costs = {}
    desc=json.loads(args.recipe.read_text(encoding="utf8"))
    check(desc.get("version")==1,"unsupported recipe version")
    root=args.source.resolve()
    src=root/"meshes"
    target=dst/"meshes"
    tools=lod.library(args.simplifier)
    models=desc["models"]
    warnings=material_warnings(models)
    houses={}
    report={"models":{}, "houses":{}, "physics_over_3cm":[], "warnings":warnings}
    rows={k:dict(v) for k,v in desc["placements"].items()}
    uses={}
    for key,row in rows.items():
        house=row.pop("house")
        houses[key]=house
        check(house in desc["houses"],"missing house")
        if "mesh" not in row:
            check(row.get("mode")=="REPLACE" and "mask" in row,"missing mesh or mask")
            continue
        mesh=row["mesh"]
        if "variant" in row:
            mesh=models[mesh]["variants"][row.pop("variant")]
            row["mesh"]=mesh
        cfg=models[mesh]
        if cfg.get("blend"):
            check(row.get("mode","ADD")=="ADD" or not cfg.get("shape",True),"shape masks require ADD")
        check(cfg["category"]==row["category"],"category mismatch")
        if row.get("mode","ADD")=="REPLACE":
            check(not (cfg.get("blend") and cfg.get("shape",True)), "shape masks not supported on lightmap")
        validate_pane(key, cfg, row)
        if cfg.get("rt"):
            check(cfg["category"] in ("furniture","props") and row.get("mode","ADD")=="ADD",
                  f"{key}: rt_proxy requires ADD furniture or props")
            row["rt_proxy"]=cfg["rt"]
        group=desc["houses"][house].get("group")
        if group and cfg["category"] in ("props","furniture"):
            check(1<=group<=31 and row.get("mode","ADD")=="ADD","stream group")
            row["stream_group"]=str(group)
        uses.setdefault(mesh,[]).append(key)
    for row in rows.values():
        for field in ("mesh","legacy_mesh","rt_proxy"):
            if field in row: safe(target,row[field])
    for spec in desc.get("cloth",[]):
        bedding.export(src,target,rows,spec)
    unique={}
    rt_count=0
    for name,keys in uses.items():
        cfg={**desc["categories"][models[name]["category"]], **models[name]}
        check(cfg.get("surface") in desc["surfaces"],"unknown surface")
        validate_source(cfg)
        path=safe(target,name+".ogf")
        geo=None
        if "blend" in cfg:
            validate_height(root,cfg.get("height",{}))
            geo=export_blend(args,cfg,safe(getattr(args,"blend_root",None) or root,cfg["blend"]),path)
            grain.card(geo,root/"textures",dst/"review"/(path.stem+".png"))
            for layer in cfg["materials"].values():
                image=safe(root/"textures",layer["texture"]+".dds")
                with Image.open(image) as tex:
                    check(list(tex.size)==layer["size"],"density texture resolution")
                write(safe(dst,image.relative_to(root).as_posix()),image.read_bytes())
            if cfg.get("height"):
                for layer in cfg["height"].values():
                    grid=safe(root,layer["file"])
                    write(safe(dst,layer["file"]),grid.read_bytes())
        elif "subset" in cfg:
            write(path,refuge_rt.subset(safe(src,cfg["source"]+".ogf").read_bytes(),cfg["subset"]))
        elif not path.exists():
            write(path,safe(src,name+".ogf").read_bytes())
        if "sha256" in cfg:
            check(file_hash(path)==cfg["sha256"], f"{name}: source hash mismatch")
        validate_masks(path,root/"textures/hd_pbr/library.txt")
        audit_ogf(path,cfg,warnings)
        parts=lod.decode(args.decoder,path)
        pos=np.concatenate([x for x,_,_ in parts])
        tris=sum(len(j)//3 for _,_,j in parts)
        bounds=[pos.min(0).tolist(),pos.max(0).tolist()]
        if "collision" in cfg:
            tri=np.load(safe(root,cfg["collision"]),allow_pickle=False)
            for idx,cm in physics_errors(pos,tri):
                report["physics_over_3cm"].append(dict(model=name,vertex=idx,cm=cm))
        elif "physics" in cfg:
            for face,axis,cm in discrepancy(bounds,cfg["physics"]):
                report["physics_over_3cm"].append([name,face,axis,cm])
        elif geo is not None:
            raise ValueError(f"{name}: physics reference missing")
        else:
            warnings.append(name+": no original physics bounds")
        cost=sum(len(p)*32+2*len(j) for p,_,j in parts)
        metrics=[]
        if cfg.get("lod",True):
            levels,px,metrics=lod.build(tools,parts,cfg.get("screen",{}))
            data=lod.encode(path.read_bytes(),parts,levels,px)
            write(path.with_suffix(".hdlod"),data)
            cost+=len(data)
        rt=0
        if cfg.get("rt"):
            out=safe(target,cfg["rt"]+".ogf")
            out.parent.mkdir(parents=True,exist_ok=True)
            if geo is not None:
                reduced=[]
                for part,lock,(v,f,tex,w) in zip(parts,lod.locks(parts),geo,strict=True):
                    ids,_=lod.simplify(tools,part,lock,max(1,int(len(f)*.28)),cfg.get("rt_error",.03))
                    reduced.append((v,ids.reshape(-1,3),tex,w))
                write(out,model(reduced,True))
            elif "simplify" in cfg:
                check(args.proxy_dll, "--proxy-dll is required for 1W proxy reduction")
                refuge_rt.proxy(path,out,refuge_rt.library(args.proxy_dll),**cfg["simplify"])
            else:
                write(out,safe(src,cfg["rt"]+".ogf").read_bytes())
            proxy=lod.decode(args.decoder,out)
            check(len(parts)==len(proxy), "proxy part count")
            rt=sum(len(j)//3 for _,_,j in proxy)
            check_proxy(tris,rt,cfg.get("exception"))
        elif cfg["category"] in ("furniture","props"):
            check(cfg.get("use_full",False),"missing RT proxy")
            rt=tris
            check_proxy(tris,rt,cfg.get("exception"))
        active = traced_count(rows, keys)
        if not active:
            rt=0
        if rt:
            rt_count+=active
            cost+=rt*144+4096
        else:
            if cfg["category"] in ("architectural","structural"):
                cost+=tris*264
        limits(tris,rt_count,0,cfg["max_triangles"],0)
        unique[name]=(tris,cost,len(pos)+1024)
        report["models"][name]=dict(triangles=tris,rt=rt,screen=metrics,bounds=bounds,
                                    exception=cfg.get("exception"),surface=cfg["surface"])
    for spec in desc.get("cloth",[]):
        bedding.check_proxies(target,rows,spec)
    level=safe(dst/"levels",desc["level"])
    for row in rows.values():
        if "mask" in row:
            mask=row["mask"]+".hdmask"
            path=safe(root/"levels"/desc["level"],mask)
            check(path.stat().st_size>=16,"empty mask")
            check(file_hash(path)==desc["masks"][row["mask"]]["sha256"],"mask hash mismatch")
            data = path.read_bytes()
            for contract in desc["masks"][row["mask"]].get("contours", []):
                from check_contour import check as check_contour
                breaks = check_contour(path, contract)
                check(not breaks, f"{mask}: {len(breaks)} broken boundary edges, first {breaks[:1]}")
            patch_costs[row["mask"]] = validate_patch_shapes(data, root/'textures/hd_pbr/library.txt')
            write(safe(level,mask),data)
    for name in desc.get("files",[]):
        write(safe(dst,name),safe(root,name).read_bytes())
    metadata = {key:{k:m[k] for k in ("surface","height","variants","materials") if k in m}
                for key,m in models.items()}
    write(dst/"hd-models.json",(json.dumps(metadata,sort_keys=True,indent=2)+"\n").encode())
    images=sum(p.stat().st_size for p in (dst/"textures").rglob("*.dds"))
    total=images
    charged=set()
    for h,policy in desc["houses"].items():
        seen=set()
        # Count the texture set conservatively per house, just once village-wide.
        size=triangles=0
        for k,m in houses.items():
            if h!=m: continue
            row=rows[k]
            if "mask" in row:
                n=patch_costs[row["mask"]]
                size+=n
                total+=n
                triangles+=desc["masks"][row["mask"]]["inserted"]
            if "mesh" not in row: continue
            mesh=row["mesh"]
            n,shared,per=unique[mesh]
            triangles+=n
            size+=per+(0 if mesh in seen else shared)
            total+=per+(0 if mesh in charged else shared)
            charged.add(mesh)
            seen.add(mesh)
        check(triangles<=policy["max_triangles"],"house triangle limit")
        check_budget(size+images,policy["budget_mb"])
        report["houses"][h]=dict(triangles=triangles,bytes=size+images)
    check_budget(total,desc["budget_mb"])
    report.update(bytes=total,rt_placements=rt_count)
    ini=[]
    for key,row in rows.items():
        ini.append("["+key+"]")
        for field,value in row.items():
            check("\n" not in str(value) and "\r" not in str(value),"invalid manifest value")
            ini.append(f"{field} = {value}")
        ini.append("")
    write(level/"level.hddecor","\n".join(ini).encode("ascii"))
    report["hashes"]={p.relative_to(dst).as_posix():file_hash(p) for p in sorted(dst.rglob("*")) if p.is_file()}
    write(dst/"hd-report.json",(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+"\n").encode())
    for item in warnings: print("!",item)
    print("estimated bytes",total,"RT placements",rt_count)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    for arg in ("recipe","source","destination"):
        ap.add_argument(arg,type=Path)
    ap.add_argument("--blend-root",type=Path,help="read .blend sources outside gamedata")
    for name in ("decoder","simplifier","proxy-dll","blender"):
        ap.add_argument("--"+name,type=Path,required=name in ("decoder","simplifier"))
    args=ap.parse_args()
    if args.blender is None and any(m.get("blend") for m in json.loads(
            args.recipe.read_text(encoding="utf8"))["models"].values()):
        ap.error("--blender is required for .blend sources")
    dst=args.destination.resolve()
    if dst.exists(): ap.error("destination must be new")
    dst.parent.mkdir(parents=True,exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
            stage=Path(tmp)/"bundle"
            build(args,stage)
            stage.rename(dst)
    except (ValueError,KeyError,IndexError,TypeError,OSError,subprocess.CalledProcessError) as error:
        ap.error(str(error))


if __name__=="__main__":
    main()
