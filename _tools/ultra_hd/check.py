"""Check the reference fixture in a temporary directory without launching the game."""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from runner import build
from scene import audit, camera, inspect
from veranda_lods import distance_budget

kit = Path(__file__).resolve().parent
data = kit.parents[1] / "mod_overrides/gunslinger/gamedata"


def check():
    scene = json.loads((kit / "veranda.json").read_text())
    report = audit(scene, data, None)
    assert report["triangles"] == 33189, (
        "Review the reference budget after scene changes"
    )
    # The full-fidelity source fixture remains available at fb2fe01.
    assert sum(len_info["leaves"] for len_info in report["assets"].values()) == 40
    assert report["assets"]["cordon_hd/porch_runner"]["triangles"] == 4206
    # Sample the approach along the yard path using the renderer's sphere centres.
    for metres, expected in [
        (2, 33189),
        (4.6, 33189),
        (6.6, 24976),
        (8.45, 18884),
        (10.6, 10949),
        (12.5, 3564),
        (15.6, 0),
    ]:
        tris, leaves = distance_budget(data, scene, [-170.108, -18.1, -137.4 - metres])
        assert tris == expected, (metres, tris, leaves)
    for eye, target in scene["cameras"].values():
        assert distance_budget(data, scene, eye) == (33189, 40)
        track = np.frombuffer(camera([eye, target]), "<f4").reshape(-1, 4, 4)
        assert len(track) == 300
        pose = np.linalg.inv(track[0])
        assert np.allclose(pose[3, :3], eye, rtol=0, atol=0.0001)
        direction = np.subtract(target, eye)
        assert np.allclose(
            pose[2, :3], direction / np.linalg.norm(direction), atol=0.0001
        )
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        for full, count in [(True, 26448), (False, 1720)]:
            f = tmp / f"runner_{full}.ogf"
            build(f, scene["origin"], full)
            assert inspect(f)["triangles"] == count
        atlas = tmp / "floor.dds"
        subprocess.run(
            [sys.executable, str(kit.parent / "bake_veranda_contacts.py"), str(atlas)],
            check=True,
        )
        assert (
            atlas.read_bytes()
            == (data / "textures" / (scene["floor_bump"] + ".dds")).read_bytes()
        )
    print("Reference mesh counts, camera transforms and contact atlas verified.")


if __name__ == "__main__":
    check()
