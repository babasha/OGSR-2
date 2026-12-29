"""Decode r_gi_reference captures. Requires Python 3, NumPy and Pillow."""
from pathlib import Path
import argparse
import struct

import numpy as np
from PIL import Image

LUMA = np.array([0.2126, 0.7152, 0.0722])


def load(path):
    with Path(path).open("rb") as stream:
        magic, w, h, samples = struct.unpack("<4I", stream.read(16))
        if (magic != 0x31335450 or not w*h or not 256 <= samples <= 1024 or samples % 8
                or Path(path).stat().st_size != 16 + w*h*80):
            raise ValueError("Invalid reference header or file size")
        pixels = np.fromfile(stream, "<f4").reshape(h, w, 5, 4)
    valid = pixels[:, :, 0, 3] > 0
    if (not valid.any() or not np.isfinite(pixels[valid]).all()
            or not (pixels[:, :, 3:, 3][valid] == samples // 2).all()):
        raise ValueError("Invalid pixels or incomplete accumulation")
    pixels[~valid] = 0
    vddgi = pixels[:, :, 2, :3]
    even, odd = (pixels[:, :, i, :3] * (2 / samples) for i in (3, 4))
    return samples, valid, vddgi, (even + odd) / 2, (even - odd) / 2


def box_sum(a, radius=4):
    # Same 9x9 window on both inputs. No denoising of source data.
    s = np.pad(a.astype(np.float64), (radius + 1, radius)).cumsum(0).cumsum(1)
    k = radius*2 + 1
    return s[k:, k:] - s[:-k, k:] - s[k:, :-k] + s[:-k, :-k]


def render(path, prefix):
    samples, valid, v, ref, half_diff = load(path)
    white = max(float(np.percentile((ref @ LUMA)[valid], 98)), 1e-6)

    def save(label, rgb):
        rgb[~valid] = (0.07, 0.09, 0.12)
        Image.fromarray(np.rint(255*np.clip(rgb, 0, 1)).astype("uint8")).save(
            str(prefix) + "-" + label + ".png")

    for label, rgb in (("gather", v), ("pt", ref)):
        light = np.maximum(rgb, 0) / white
        save(label, np.sqrt(light / (light + 0.5)))

    count = np.maximum(1, box_sum(valid))
    a, b = (np.maximum(box_sum(rgb @ LUMA) / count, 0) for rgb in (v, ref))
    eps = white * 1e-4
    stops = np.clip(np.log2((a+eps)/(b+eps)), -1, 1)
    neutral = np.array([0.14, 0.16, 0.19])
    tint = np.where(stops[:, :, None] > 0, [1., .53, .21], [.18, .74, 1.])
    save("delta", neutral + (tint-neutral)*abs(stops[:, :, None]))
    noise = np.clip(abs(box_sum(half_diff @ LUMA)) / count / (b+eps), 0, 1)
    save("noise", neutral + noise[:, :, None] * (np.array([1., .82, .36])-neutral))
    print(f"{prefix}: {samples} spp, {valid.sum()} valid pixels, preview white {white:.6f}")
    return white


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    parser.add_argument("prefix", type=Path)
    args = parser.parse_args()
    render(args.file, args.prefix)
