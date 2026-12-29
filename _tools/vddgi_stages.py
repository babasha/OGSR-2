"""Read r_gi_stages 1 + r_gi_reference captures. See docs/VDDGI-portals.md."""
import argparse
from pathlib import Path
import struct

import numpy as np

from vddgi_openings import BOXES
from vddgi_reference import LUMA


def read_stages(path):
    with path.open('rb') as stream:
        magic, width, height, spp = struct.unpack('<4I', stream.read(16))
    if (magic != 0x31375347 or not width*height or not 256 <= spp <= 1024 or spp % 8
            or path.stat().st_size != 16 + width*height*144):
        raise ValueError(f'{path}: invalid stage header or length')
    data = np.memmap(path, dtype='<f4', mode='r', offset=16, shape=(height, width, 9, 4))
    valid = data[:, :, 0, 3] > 0
    full = data[:, :, 6, 3] > 0
    if (not valid.any() or not full.any() or not np.isfinite(data).all()
            or not (data[:, :, 3:5, 3][valid] == spp // 2).all()):
        raise ValueError(f'{path}: incomplete or non-finite capture')
    native_pt = (data[:, :, 3, :3] + data[:, :, 4, :3]) @ LUMA / spp
    full_pt = data[:, :, 8, :3] @ LUMA / spp
    raw, spatial, plain, strict = np.moveaxis(data[:, :, 5], 2, 0)
    resolved = data[:, :, 2, :3] @ LUMA
    current = data[:, :, 8, 3]
    return (valid, data[:, :, 1, 3], native_pt, (raw, spatial, resolved)), (
        full, data[:, :, 7, 3], full_pt, (plain, current, strict))


def errors(capture, scene):
    valid, depth, pt, estimates = capture
    h, w = valid.shape
    if (w, h) not in ((636, 338), (1272, 676)):
        raise ValueError("Cordon masks need 636x338 or 1272x676")
    scale = w // 636
    roi = np.zeros_like(valid)
    for x, y, right, bottom in BOXES[scene]:
        roi[y*scale:bottom*scale, x*scale:right*scale] = True
    roi &= valid
    edge = np.zeros_like(valid)
    for axis in (0, 1):
        curve = np.roll(depth, 1, axis) + np.roll(depth, -1, axis) - 2*depth
        edge |= abs(curve) > .02*depth
    for label, mask in (('openings', roi), ('edges', roi & edge), ('flat', roi & ~edge)):
        energy = pt[mask].sum()
        if energy <= 0:
            raise ValueError(f'{scene}/{label}: no reference energy')
        yield label, int(mask.sum()), [100*abs(v[mask]-pt[mask]).sum()/energy for v in estimates]


def contrast(path, scene):
    """Window detail: select bright and dim bands on even paths, score on odd."""
    (valid, _, _, estimates), _ = read_stages(path)
    h, w = valid.shape
    if (w, h) not in ((636, 338), (1272, 676)):
        raise ValueError("Unexpected grid for Cordon masks")
    data = np.memmap(path, dtype='<f4', mode='r', offset=16, shape=(h, w, 9, 4))
    scale = w // 636
    region = np.zeros_like(valid)
    for x, y, right, bottom in BOXES[scene]:
        region[y*scale:bottom*scale, x*scale:right*scale] = True
    region &= valid
    count = data[:, :, 3, 3][region]
    rank, test = (data[:, :, j, :3][region] @ LUMA / count for j in (3, 4))
    low, high = np.quantile(rank, [.25, .75])
    def difference(values):
        return values[rank >= high].mean() - values[rank <= low].mean()
    span = difference(test)
    if span <= 0 or low == high:
        raise ValueError("No measurable contrast")
    return [100 * difference(v[region]) / span for v in estimates]


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folders', nargs='+', type=Path)
    args = parser.parse_args()
    print('native: raw spatial history | screen: bilinear depth16 depth64 (absolute error %)')
    for folder in args.folders:
        for scene in BOXES:
            path = folder / (scene + '.bin')
            print(folder.name, scene, "contrast_pct", *(f"{v:.2f}" for v in contrast(path, scene)))
            for grid, capture in zip(('native', 'screen'), read_stages(path)):
                for label, count, row in errors(capture, scene):
                    print(folder.name, scene, grid, label, count, *(f'{v:.2f}' for v in row))
