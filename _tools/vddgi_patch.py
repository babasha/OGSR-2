"""Inspect GP01/GP02 captures of first-order sunlight from a selected world box."""
import argparse
from pathlib import Path
import struct

import numpy as np
from vddgi_reference import LUMA


def read_patch(path, *, receiver=False, solar=False):
    with path.open("rb") as stream:
        magic, w, h, spp = struct.unpack("<4I", stream.read(16))
        expected = (0x34305047, 0x35305047) if receiver else (0x31305047, 0x32305047)
        if solar:
            if not receiver:
                raise ValueError("solar measurements require receiver data")
            expected = (0x36305047,)
        if (magic not in expected or not w*h or not 256 <= spp <= 1024 or spp % 8
                or path.stat().st_size != 40 + w*h*80):
            raise ValueError(f"{path}: invalid patch header or size")
        lo, hi = np.fromfile(stream, "<f4", count=6).reshape(2, 3)
        pixels = np.fromfile(stream, "<f4").reshape(h, w, 5, 4)
    valid = pixels[:, :, 0, 3] > 0
    if (not np.all(lo < hi) or not valid.any() or not np.isfinite(pixels[valid]).all()
            or not (pixels[:, :, 3:, 3][valid] == spp).all()):
        raise ValueError(f"{path}: invalid bounds or incomplete capture")
    pixels[~valid] = 0
    pos, normal, gather, sun, patch = np.moveaxis(pixels, 2, 0)
    if np.any(patch[:, :, :3] > sun[:, :, :3] + 1e-5):
        raise ValueError(f"{path}: selected contribution exceeds total")
    result = dict(white=magic in (0x32305047, 0x34305047), lo=lo, hi=hi, valid=valid, pos=pos[:, :, :3], normal=normal[:, :, :3],
                direct=gather[:, :, 3],
                sun=sun[:, :, :3] / spp, patch=patch[:, :, :3] / spp)
    if receiver:
        result["kernels"] = gather[:, :, :3]
    else:
        result["cache"] = gather[:, :, :3] @ LUMA
    return result


def receivers(data):
    p, n, lo, hi = (data[k] for k in ("pos", "normal", "lo", "hi"))
    inside = data["valid"] & np.all((p >= lo) & (p <= hi), axis=2)
    yield "source", inside
    for label, mask in (("wall", abs(n[:, :, 1]) < .2), ("ceiling", n[:, :, 1] < -.9)):
        yield label, data["valid"] & ~inside & mask


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--receivers", nargs=6, type=float, metavar=("X0","Y0","Z0","X1","Y1","Z1"),
                        help="limit receiving surfaces to this world box")
    args = parser.parse_args()
    data = read_patch(args.capture)
    print("Surface", "white 0.75" if data["white"] else "scene materials")
    print("Bounds", data["lo"], data["hi"])
    region = data["valid"]
    if args.receivers:
        a, b = np.asarray(args.receivers).reshape(2, 3)
        if not np.all(a < b):
            parser.error("receiver bounds must be ordered")
        region = np.all((data["pos"] > a) & (data["pos"] < b), axis=2)
    for label, mask in receivers(data):
        mask = mask & region
        if mask.any():
            sun, patch = [float((data[k][mask] @ LUMA).mean()) for k in ("sun", "patch")]
            share = f"{100*patch/sun:.2f}%" if sun > 0 else "n/a"
            print(label, int(mask.sum()), f"all sun {sun:.7f} selected {patch:.7f} share {share}")
