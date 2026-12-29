"""Generate the entrance camera loop or measure Vulkan logs and vk_shot images."""
import argparse
import csv
from pathlib import Path
import re

import numpy as np
from PIL import Image, ImageStat


def route(path):
    camera = np.array([
        [.99988746643, 3.86107e-12, .014999437146, 0],
        [.000119994213, .999967992306, -.007999015041, 0],
        [-.014998956583, .007999914698, .999855518341, 0],
        [-170.2499847412, -18.77000045776, -141, 1],
    ], dtype=np.float32)
    with path.open("xb") as output:
        for z in (-144, -144, -142, -140, -138, -136, -134, -134, -136, -138, -140, -142):
            camera[3, 2] = z
            output.write(np.linalg.inv(camera).astype("<f4").tobytes())


def timing(log):
    windows = []
    active = False
    for line in log.read_text(errors="replace").splitlines():
        if "*** Playing demo:" in line:
            if active:
                break
            active = "vddgi15.xrdemo" in line
        if active and "[VK Frame] n=" in line:
            match = re.search(r"n=(\d+).*cpu avg=([\d.]+).*?p99=([\d.]+).*gpu avg=([\d.]+)", line)
            if not match:
                raise ValueError(line)
            windows.append(tuple(map(float, match.groups())))
    # First window may include the previous camera and cache allocation.
    if len(windows) < 2:
        raise ValueError("Need two or more profiler windows during vddgi15 playback")
    n, frame, p99, gpu = np.array(windows[1:]).T
    ms = np.average(frame, weights=n)
    print(f"{int(n.sum())} frames, {ms:.2f} ms, {1000/ms:.1f} FPS, "
          f"GPU zones {np.average(gpu, weights=n):.2f} ms, "
          f"window p99 {p99.min():.2f}-{p99.max():.2f} ms")


def samples(folder):
    for path in sorted(folder.glob("f*.tga"), key=lambda p: int(p.stem[1:])):
        with Image.open(path) as im:
            w, h = im.size
            box = (round(.504*w), round(.451*h), round(.518*w), round(.492*h))
            yield int(path.stem[1:]), round(ImageStat.Stat(im.crop(box).convert("L")).mean[0], 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--route", type=Path, help="new vddgi15.xrdemo file")
    parser.add_argument("--log", type=Path)
    parser.add_argument("--shots", type=Path, help="folder of f<number>.tga captures")
    args = parser.parse_args()
    if args.route:
        route(args.route)
    if args.log:
        timing(args.log)
    if args.shots:
        with (args.shots / "motion.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["request", "display_luma"])
            writer.writerows(samples(args.shots))
