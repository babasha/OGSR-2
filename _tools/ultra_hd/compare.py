"""Build a local slider from matching, ungraded vk_shot TGA captures."""

import argparse
import json
import re
from pathlib import Path

from PIL import Image

p = argparse.ArgumentParser(description=__doc__)
for name in ("scene", "before", "after", "output"):
    p.add_argument(name, type=Path)
args = p.parse_args()
names = list(json.loads(args.scene.read_text(encoding="utf-8-sig"))["cameras"])
if not names:
    raise ValueError("No cameras")
for name in names:
    if not re.fullmatch("[a-z0-9_]+", name):
        raise ValueError(name)
    with (
        Image.open(args.before / (name + ".tga")) as a,
        Image.open(args.after / (name + ".tga")) as b,
    ):
        if a.size != b.size:
            raise ValueError(f"Resolution mismatch for {name}")
args.output.mkdir(parents=True, exist_ok=False)
for name in names:
    for side in ("before", "after"):
        with Image.open(getattr(args, side) / (name + ".tga")) as frame:
            frame.convert("RGB").save(args.output / (name + "-" + side + ".png"))
template = Path(__file__).with_suffix(".html").read_text(encoding="utf8")
(args.output / "index.html").write_text(
    template.replace("__CAMERAS__", json.dumps(names)), encoding="utf8"
)
