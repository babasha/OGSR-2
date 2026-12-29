"""Measure the linear first diffuse bounce from a stationary FB01 dump."""
import argparse
from pathlib import Path
import struct

import numpy as np
from PIL import Image

from vddgi_energy import ROOM
from vddgi_reference import LUMA


def read_first(path):
    with path.open("rb") as stream:
        magic, w, h, spp = struct.unpack("<4I", stream.read(16))
        if (magic != 0x31304246 or not w*h or not 256 <= spp <= 1024 or spp % 8
                or path.stat().st_size != 16 + w*h*80):
            raise ValueError(f"{path}: invalid FB01 header or size")
        pixels = np.fromfile(stream, "<f4").reshape(h, w, 5, 4)
    valid = pixels[:, :, 0, 3] > 0
    if (not valid.any() or not np.isfinite(pixels[valid]).all()
            or not (pixels[:, :, 3:, 3][valid] == spp).all()):
        raise ValueError(f"{path}: invalid or incomplete capture")
    pixels[~valid] = 0
    return valid, pixels[:, :, 2, :3], pixels[:, :, 3, :3]/spp, pixels[:, :, 4, :3]/spp


def analyze(path, prefix=None, room=False):
    valid, cache, sun, sky = read_first(path)
    ref = sun + sky
    h, w = valid.shape
    if prefix:
        white = max(float(np.percentile((ref @ LUMA)[valid], 98)), 1e-6)
        for label, rgb in (("cache", cache), ("pt", ref), ("sun", sun), ("sky", sky)):
            signal = np.maximum(rgb, 0) / white
            display = np.sqrt(signal / (signal + 0.5))
            display[~valid] = (0.07, 0.09, 0.12)
            Image.fromarray(np.rint(255*display).astype("uint8")).save(f"{prefix}-{label}.png")
    boxes = {"all": (0, 0, 2544, 1353)}
    if room:
        boxes.update(ROOM)
    for name, box in boxes.items():
        x, y, r, b = np.rint(np.array(box) * [w/2544, h/1353, w/2544, h/1353]).astype(int)
        area = np.s_[y:b, x:r]
        mask = valid[area]
        if not mask.any():
            raise ValueError(f"No valid receivers in {name}")
        c, s, k = [float((v[area][mask] @ LUMA).mean()) for v in (cache, sun, sky)]
        error = f"{100*(c/(s+k)-1):+.2f}%" if s+k > 1e-8 else "n/a"
        print(f"{name:9} cache {c:.6f} PT {s+k:.6f} sun {s:.6f} sky {k:.6f} delta {error}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--prefix", help="write four previews with a shared display curve")
    parser.add_argument("--room", action="store_true", help="include fixed j3n5 screen regions")
    args = parser.parse_args()
    analyze(args.capture, args.prefix, args.room)
