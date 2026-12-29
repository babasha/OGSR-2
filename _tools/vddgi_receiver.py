"""Build offline GI_RECEIVER_METER shaders or read their RGB measurements."""
import argparse
from pathlib import Path
import subprocess


def variants():
    for name in ("world_lmap", "world_vlit", "world_lmap_fade", "world_vlit_fade"):
        for suffix, defs in (("", []), ("_earlyz", ["EARLY_ZTEST"])):
            yield name, name + suffix, defs
            yield name, name + suffix + "_bl", defs + ["WORLD_BINDLESS"]
    yield "tonemap", "tonemap", []


def build(folder):
    src = Path(__file__).resolve().parents[1] / "ogsr_engine/Layers/xrRenderVulkan/shaders"
    folder = folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if any(folder.iterdir()):
        raise ValueError("Use an empty output directory for diagnostic shaders")
    for name, output, defs in variants():
        dest = folder / (output + ".frag.spv")
        subprocess.run(["glslc", "--target-env=vulkan1.3", "-fshader-stage=fragment",
                        "-DGI_RECEIVER_METER", *["-D"+d for d in defs],
                        name + ".frag.glsl", "-o", str(dest)], cwd=src, check=True)
        subprocess.run(["spirv-val", "--target-env", "vulkan1.3", str(dest)], check=True)


def measure(args):
    import numpy as np
    from PIL import Image
    with Image.open(args.capture) as img:
        rgb = np.asarray(img.convert("RGB"))
    h, w = rgb.shape[:2]
    x, y, right, bottom = args.box or (0, 0, w, h)
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        raise ValueError("Region outside screenshot")
    area = rgb[y:bottom, x:right]
    gain = 1 if args.mode == "surface" else 8
    values = (area.astype(np.float64) / 255) ** 2 / gain
    labels = {"surface": ("albedo", "visibility", "detail"),
              "lighting": ("lighting", "duplicate", "diffuse"),
              "tone": ("exposed", "graded", "reinhard"),
              "gi": ("incident", "occluded", "diffuse")}
    for i, label in enumerate(labels[args.mode]):
        print(f"{label}: {values[:,:,i].mean():.7f}  saturated: {(area[:,:,i]==255).mean():.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    cmd = parser.add_subparsers(dest="action", required=True)
    cmd.add_parser("build").add_argument("folder", type=Path)
    read = cmd.add_parser("measure")
    read.add_argument("capture", type=Path)
    read.add_argument("mode", choices=("gi", "surface", "lighting", "tone"))
    read.add_argument("--box", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"))
    options = parser.parse_args()
    if options.action == "build":
        build(options.folder)
    else:
        measure(options)
