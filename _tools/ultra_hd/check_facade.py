"""Compare native-size, matched camera captures. Scores are fractions of ROI area."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


def steps(a):
    # A horizontal run longer than a board groove, with a sharp vertical step.
    row = cv2.blur(a, (12, 3))
    return float(np.mean(np.abs(row[4:] - row[:-4]) > 6))


def grid(a):
    # Same-size discontinuities on BOTH axes. Reject high-variance grass edges.
    scores = []
    for w in (5, 9):
        mean = cv2.blur(a, (2*w, 2*w))
        var = cv2.blur(a*a, (2*w, 2*w)) - mean*mean
        z = cv2.blur(a, (w, w))
        c = z[w:-w, w:-w]
        x = abs(2*c - z[w:-w, 2*w:] - z[w:-w, :-2*w])
        y = abs(2*c - z[2*w:, w:-w] - z[:-2*w, w:-w])
        valid = (var[w:-w, w:-w] < 25) & (c > 18)
        scores.append(np.mean(valid & (np.minimum(x, y) > 3)))
    return float(np.mean(scores))


def compare(config, reference, candidate):
    result = {}
    for item in config:
        name, box = item['metric'], tuple(item['box'])
        scores = []
        for folder, field in ((reference, 'reference'), (candidate, 'candidate')):
            with Image.open(folder / item[field]) as image:
                if image.size != tuple(item['size']) or image.getbbox() is None:
                    raise ValueError(f"invalid frame: {folder / item[field]}")
                pixels = np.asarray(image.crop(box).convert('L'), np.float32)
                scores.append({'steps': steps, 'grid': grid}[name](pixels))
        limit = scores[0] + item['margin']
        result[name] = dict(reference=scores[0], current=scores[1], limit=limit,
                            regression=scores[1] > limit)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('recipe', 'reference', 'candidate'):
        parser.add_argument(arg, type=Path)
    args = parser.parse_args()
    checks = compare(json.loads(args.recipe.read_text('utf8')), args.reference, args.candidate)
    print(json.dumps(checks, indent=2))
    raise SystemExit(int(any(item['regression'] for item in checks.values())))
