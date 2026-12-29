"""Build additive detail tiers from the optimized veranda at 632a1ea.

Keep each render leaf exactly once and retain parent bounds/pivot. This preserves
the existing sky visibility sample and distance centre for all pieces of a prop.
Stock geometry under the optional dressing stays visible beyond every tier.
"""

import argparse
import subprocess
from pathlib import Path

from mesh import chunks, mk

# Child IDs belong to the pinned fixture only. Short ranges first for hardware,
# small flakes and wires. Keep structural trim and opaque wall faces together.
TIERS = {
    "boards": [("", 14, [0, 2, 3, 4, 5]), ("_pins", 5.7, [1])],
    "paper": [
        ("", 12, [0, 1, 3, 6]),
        ("_moulding", 9, [2]),
        ("_wire", 7.5, [4]),
        ("_flakes", 5.8, [5, 7, 8]),
    ],
    "entry": [("", 14, [0, 1, 2]), ("_chips", 5.9, [3, 4])],
    "pail": [("", 10.5, [0, 1, 2, 3])],
    "runner": [("", 9.5, [0])],
    "fall": [("", 7.25, list(range(9)))],
    "drift": [("", 5.6, list(range(5)))],
    "motes": [("", 5.4, [0])],
}


def build(output):
    root = Path(__file__).resolve().parents[2]

    def source(path):
        return subprocess.check_output(
            ["git", "show", "632a1ea:mod_overrides/gunslinger/gamedata/" + path],
            cwd=root,
        )

    target = output / "meshes/cordon_hd"
    target.mkdir(parents=True, exist_ok=False)
    for name, groups in TIERS.items():
        tag = "porch_" + name
        base = source("meshes/cordon_hd/" + tag + ".ogf")
        c = dict(chunks(base))
        parts = dict(chunks(c[9]))
        if sorted(i for _, _, ids in groups for i in ids) != sorted(parts):
            raise ValueError("Invalid partition: " + name)
        for suffix, _, ids in groups:
            c[9] = mk(dict(enumerate(parts[i] for i in ids)))
            (target / (tag + suffix + ".ogf")).write_bytes(mk(c))
    # Output a fragment for the dedicated block, never overwrite other placements.
    rows = []
    for row in source("levels/l01_escape/level.decor").decode().splitlines():
        if not row.startswith("cordon_hd" + chr(92) + "porch_"):
            continue
        key, *values = row.split()
        for suffix, radius, _ in TIERS[key.split("porch_")[1]]:
            rows.append(
                (key + suffix).ljust(44) + " ".join(values[:4]) + f" hd={radius}"
            )
    (output / "veranda.decor").write_text(
        "\n".join(rows) + "\n", encoding="utf8", newline="\n"
    )


def distance_budget(data, cfg, eye):
    """Match CollectLevelDecor's distance test, before frustum culling."""
    import struct

    import numpy as np
    from scene import audit

    report = audit(cfg, data, None)
    tris = leaves = 0
    for e in report["entries"]:
        if e["placement"][3] != 0 or e["hd"] is None:
            raise ValueError(e)
        blob = (data / "meshes" / (e["mesh"] + ".ogf")).read_bytes()
        sphere = struct.unpack_from("<3f", dict(chunks(blob))[1], 28)
        centre = np.asarray(e["placement"][:3]) + sphere
        if np.linalg.norm(centre - eye) < e["hd"]:
            asset = report["assets"][e["mesh"]]
            tris += asset["triangles"]
            leaves += asset["leaves"]
    return tris, leaves


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("output", type=Path)
    build(cli.parse_args().output)
