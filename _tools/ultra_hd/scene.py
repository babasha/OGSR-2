"""Audit OGF decor, snapshot assets and build repeatable OGSR camera tracks."""

import argparse
import hashlib
import json
import re
import struct
from pathlib import Path

import numpy as np
from mesh import chunks


def inspect(path):
    raw = path.read_bytes()

    def visit(data):
        c = dict(chunks(data))
        if 9 in c:
            for _, child in chunks(c[9]):
                yield from visit(child)
        elif 4 in c:
            n = struct.unpack_from("<I", c[4])[0]
            if len(c[4]) != 4 + 2 * n or n % 3:
                raise ValueError(f"Bad indices {path}")
            if 6 in c:
                off, num, _ = struct.unpack_from("<IHH", c[6], 20)
                if off + 3 * num > n:
                    raise ValueError(path)
                n = num * 3
            yield n // 3
        else:
            raise ValueError(f"Unsupported leaf {path}")

    counts = list(visit(raw))
    if not counts:
        raise ValueError(path)
    return {
        "triangles": sum(counts),
        "leaves": len(counts),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


def audit(cfg, root, limit):
    prefix = cfg["prefix"].replace(chr(92), "/")
    if not prefix:
        raise ValueError("Use a distinct scene mesh prefix")
    entries = []
    assets = {}
    for row in (
        (root / "levels" / cfg["level"] / "level.decor")
        .read_text(encoding="utf-8-sig")
        .splitlines()
    ):
        row = row.partition(";")[0].strip()
        if not row:
            continue
        key, *fields = row.split()
        key = key.replace(chr(92), "/")
        if not key.startswith(prefix):
            continue
        path = root / "meshes" / (key + ".ogf")
        if key not in assets:
            assets[key] = inspect(path)
        entries.append(
            {
                "mesh": key,
                "placement": list(map(float, fields[:4])),
                "hd": next(
                    (float(t[3:]) for t in fields[4:] if t.startswith("hd=")), None
                ),
            }
        )
    if not entries:
        raise ValueError("No matching decor")
    total = sum(assets[e["mesh"]]["triangles"] for e in entries)
    return {
        "level": cfg["level"],
        "triangles": total,
        "limit": limit,
        "assets": assets,
        "entries": entries,
    }


def camera(pair):
    a, b = np.asarray(pair, dtype=float)

    def unit(x):
        if not np.isfinite(x).all() or np.linalg.norm(x) < 1e-7:
            raise ValueError("Invalid camera")
        return x / np.linalg.norm(x)

    z = unit(b - a)
    x = unit(np.cross([0, 1, 0], z))
    m = np.eye(4)
    m[:3, :3] = [x, np.cross(z, x), z]
    m[3, :3] = a
    return np.linalg.inv(m).astype("<f4").tobytes() * 300


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path)
    p.add_argument(
        "--gamedata",
        type=Path,
        default=Path(__file__).resolve().parents[2]
        / "mod_overrides/gunslinger/gamedata",
    )
    p.add_argument("--limit", type=int, help="Exit 2 above this near triangle budget")
    p.add_argument("--cameras", type=Path, help="New staging directory")
    args = p.parse_args()
    cfg = json.loads(args.scene.read_text(encoding="utf-8-sig"))
    report = audit(cfg, args.gamedata, args.limit)
    print(json.dumps(report, indent=2))
    if args.limit is not None and report["triangles"] > args.limit:
        raise SystemExit(2)
    if args.cameras:
        tracks = {}
        for name, pair in cfg["cameras"].items():
            if not re.fullmatch("[a-z0-9_]+", name):
                raise ValueError(name)
            tracks[name] = camera(pair)
        args.cameras.mkdir(parents=True, exist_ok=False)
        for name, data in tracks.items():
            (args.cameras / (name + ".xrdemo")).write_bytes(data)
