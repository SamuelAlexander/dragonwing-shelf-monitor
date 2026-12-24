"""SKU-110K annotations (as written by fetch_sku110k.py) and letterboxing."""
import csv
import os
from collections import defaultdict

import cv2
import numpy as np


def load_split(data, split):
    """{image name: (N, 4) float32 boxes x1, y1, x2, y2} for one split."""
    boxes = defaultdict(list)
    with open(os.path.join(os.path.expanduser(data), "annotations", f"annotations_{split}.csv")) as f:
        rd = csv.reader(f)
        next(rd)
        for r in rd:
            boxes[r[0]].append((float(r[1]), float(r[2]), float(r[3]), float(r[4])))
    return {k: np.array(v, np.float32) for k, v in boxes.items()}


def photo_path(data, name):
    """A dataset photo by its name, or any image file by its path."""
    path = name if os.path.isfile(name) else os.path.join(os.path.expanduser(data), "images", name)
    if not os.path.isfile(path):
        raise SystemExit(f"no photo at {path}")
    return path


def letterbox(img, size):
    """Scale the longer side to `size`, pad bottom and right with grey 114 (YOLOX's own)."""
    h, w = img.shape[:2]
    s = min(size / h, size / w)
    nh, nw = round(h * s), round(w * s)
    out = np.full((size, size, 3), 114, np.uint8)
    out[:nh, :nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    return out, s
