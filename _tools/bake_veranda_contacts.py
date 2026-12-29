"""Rebake the stationary Cordon veranda floor mask after moving debris.

Run with Python, numpy and Pillow. Input may be the original 2048-square BC3
bump or a previously baked atlas. The output path must be a separate file.
Use --scene for another axis-aligned, unscaled OGF 1W room.
"""

import argparse
import io
import json
import struct as st
from pathlib import Path

import numpy as np
from PIL import Image


def chunks(blob):
    pos = 0
    while pos < len(blob):
        key, size = st.unpack_from("<II", blob, pos)
        pos += 8
        if size > len(blob) - pos or key & 0x80000000:
            raise ValueError("Expected uncompressed OGF chunks")
        yield key, blob[pos : pos + size]
        pos += size


DEFAULT = Path(__file__).parent / "ultra_hd/veranda.json"


def bake(v, output, scene=DEFAULT):
    cfg = json.loads(Path(scene).read_text(encoding="utf8"))
    src = v / "textures" / (cfg["floor_bump"] + ".dds")
    pending = set(cfg["contacts"])
    if not pending:
        raise ValueError("No contact objects")
    level = v / "levels" / cfg["level"] / "level.decor"
    span = np.array(cfg["floor_size"], float)
    if span.shape != (2,) or not (span > 0).all():
        raise ValueError("Invalid floor size")
    raw = src.read_bytes()
    height, width = st.unpack_from("<II", raw, 12)
    if (
        raw[:4] != b"DDS "
        or raw[84:88] != b"DXT5"
        or width != 2048
        or height not in (2048, 4096)
    ):
        raise ValueError("Expected 2048-square BC3 bump or 2048x4096 contact atlas")
    if height == 4096:
        offset = 128
        chain = bytearray(raw[:128])
        st.pack_into("<I", chain, 28, 12)
        for mip in range(12):
            size = 2048 >> mip
            length = max(1, size // 4) ** 2 * 16
            chain += raw[offset : offset + length]
            offset += length * (2 if size >= 4 else 1)
        raw = bytes(chain)
    N = 1024
    grid = np.zeros((N, N, 4), "f")
    for line in level.read_text(encoding="utf-8-sig").splitlines():
        line = line.partition(";")[0].strip()
        if not line:
            continue
        key, *t = line.split()
        key = key.replace(chr(92), "/")
        if key not in cfg["contacts"]:
            continue
        pending.discard(key)
        channel_name = cfg["contacts"][key]
        if channel_name not in ("footprint", "auto", "lime", "wood", "organic"):
            raise ValueError(channel_name)
        if float(t[3]) != 0 or any(tag.startswith("scale") for tag in t[4:]):
            raise ValueError(key)
        c = np.array(t[:3], float) - cfg["origin"]
        for _, part in chunks(
            dict(
                chunks(
                    (v / "meshes" / (key.replace(chr(92), "/") + ".ogf")).read_bytes()
                )
            )[9]
        ):
            obj = dict(chunks(part))
            p = np.frombuffer(obj[3][8:], "<f4").reshape(-1, 15)[:, :3] + c
            name = obj[2].split(bytes(1))[0].decode()
            channel = (
                3
                if channel_name == "footprint"
                else 0
                if "crete" in name or "ston" in name
                else 2
                if "leav" in name or "musor" in name
                else 1
            )
            if channel_name in ("lime", "wood", "organic"):
                channel = ("lime", "wood", "organic").index(channel_name)
            if st.unpack_from("<I", obj[3])[0] != 0x12071980:
                raise ValueError("Expected 1W OGF " + key)
            tris = p[np.frombuffer(obj[4][4:], "<u2").reshape(-1, 3)]
            tris = tris[tris[:, :, 1].min(1) < (0.108 if channel == 3 else 0.028)]
            tri = (
                tris[:, :, [0, 2]] * [1 / span[0], -1 / span[1]] + cfg["floor_offset"]
            ) * N
            # Barycentric samples on the actual projected contact triangles.
            for i in range(9):
                for j in range(9 - i):
                    a = (
                        (tri[:, 0] * i + tri[:, 1] * j + tri[:, 2] * (8 - i - j))
                        * 0.125
                    ).astype(int)
                    a = a[(a.min(1) >= 0) & (a.max(1) < N)]
                    grid[a[:, 1], a[:, 0], channel] = 1

    if pending:
        raise ValueError(f"Missing contact objects: {sorted(pending)}")
    if not grid.any():
        raise ValueError("No contacts in floor bounds")

    def blur(a, r):
        for k in [0, 1]:
            b = np.swapaxes(a, k, 0)
            u = np.pad(b, ((r + 1, r), (0, 0), (0, 0)), mode="edge").cumsum(0)
            a = np.swapaxes((u[2 * r + 1 :] - u[: -2 * r - 1]) / (2 * r + 1), k, 0)
        return a

    g = blur(blur(grid, 2), 2)
    b = blur(blur(grid, 8), 9)
    a = blur(blur(grid, 24), 23)
    result = np.clip(g * 1.6 + b * 2.6 + a * 3, 0, 1)
    result[:, :, 3] = np.clip(
        g[:, :, 3] * 0.56 + 0.52 * b[:, :, 3] + 0.36 * a[:, :, 3], 0, 1
    )
    print(result.mean((0, 1)))
    # Preserve original BC3 normal blocks byte for byte in top half.
    head = bytearray(raw[:128])
    assert head[84:88] == b"DXT5" and st.unpack_from("I", head, 28)[0] == 12
    for off, val in [(12, 4096), (20, 8388608), (28, 13)]:
        st.pack_into("<I", head, off, val)
    out = head
    offset = 128
    data = result.repeat(2, 0).repeat(2, 1)
    for n in range(12):
        size = 2048 >> n
        sz = max(1, size // 4) ** 2 * 16
        if size >= 4:
            out += raw[offset : offset + sz]
            stream = io.BytesIO()
            Image.frombytes(
                "RGBA", (size, size), (data * 255).astype("u1").tobytes()
            ).save(stream, format="DDS", pixel_format="DXT5")
            out += stream.getvalue()[128:]
            data = data.reshape(size // 2, 2, size // 2, 2, 4).mean((1, 3))
        else:
            out += raw[offset : offset + sz]
        offset += sz
    out += raw[-16:]
    assert offset == len(raw)
    with output.open("xb") as stream:
        stream.write(out)
    print(len(out))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--gamedata",
        type=Path,
        default=Path(__file__).resolve().parents[1]
        / "mod_overrides/gunslinger/gamedata",
    )
    parser.add_argument("--scene", type=Path, default=DEFAULT)
    args = parser.parse_args()
    bake(args.gamedata, args.output, args.scene)
