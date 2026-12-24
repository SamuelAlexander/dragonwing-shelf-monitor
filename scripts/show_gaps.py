"""Draw what the gap rule finds on shelf photos: each shelf row in its color, every gap it
keeps in red, every space the emptiness check rejects in gray, and the planogram beside the
photo. The boxes are SKU-110K's hand-drawn ones (--gt) or a detector's (--det, a file that
scripts/detect.py wrote).

    python scripts/show_gaps.py --gt --names test_1103.jpg test_1189.jpg --out out/labels
    python scripts/show_gaps.py --det out/test_1103.json --names test_1103.jpg --out out/detector
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand as T  # noqa: E402
import draw  # noqa: E402
from shelf import all_gaps, check_empty, find_gaps  # noqa: E402
from sku import load_split, photo_path  # noqa: E402

GRAY = (150, 150, 150)


def planogram(rows, boxes, w, h):
    """One strip per shelf row, left to right as on the shelf: gray facings, red empty slots."""
    img = np.full((h, w, 3), T.BG[::-1], np.uint8)
    if not rows:
        return img
    x0 = min(boxes[r.idx, 0].min() for r in rows)
    k = (w - 140) / (max(boxes[r.idx, 2].max() for r in rows) - x0)
    step = h / len(rows)
    for n, r in enumerate(rows):
        a, b = int(n * step + step * 0.2), int(n * step + step * 0.8)
        draw.text(img, (14, (a + b) // 2 - 12), f"Row {n + 1}", 20)
        for x1, x2 in boxes[r.idx][:, [0, 2]]:
            cv2.rectangle(img, (int(120 + (x1 - x0) * k) + 1, a), (int(120 + (x2 - x0) * k) - 1, b), GRAY, -1)
        for g in r.gaps:
            cv2.rectangle(img, (int(120 + (g.x1 - x0) * k), a), (int(120 + (g.x2 - x0) * k), b), T.bgr(T.ALERT), 4)
    return img


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--split", default="test")
    ap.add_argument("--names", nargs="+", required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--gt", action="store_true", help="use the dataset's hand-drawn boxes")
    src.add_argument("--det", help="detections JSON from scripts/detect.py")
    ap.add_argument("--empty-thr", type=float, default=0.047, help="edge density below which a gap looks empty")
    ap.add_argument("--out", required=True, help="folder for the pictures")
    a = ap.parse_args()
    data = os.path.expanduser(a.data)
    src = load_split(data, a.split) if a.gt else json.load(open(a.det))["detections"]
    os.makedirs(a.out, exist_ok=True)
    for name in a.names:
        b = np.array(src[name], np.float32)
        b = b.reshape(len(b), -1)[:, :4]
        img = cv2.imread(photo_path(data, name))
        rows, tilt = find_gaps(b)
        rejected = check_empty(img, rows, a.empty_thr)
        kept = all_gaps(rows)
        vis = img.copy()
        draw.rows(vis, rows, b, tilt)
        draw.boxes(vis, [g.box for g in rejected], GRAY, 4)
        draw.boxes(vis, [g.box for g in kept], T.ALERT, 6)
        vis = np.hstack([vis, planogram(rows, b, 900, vis.shape[0])])
        cv2.imwrite(os.path.join(a.out, os.path.basename(name)), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        print(name, len(b), "boxes", len(rows), "rows", len(kept), "kept", len(rejected), "rejected")


if __name__ == "__main__":
    main()
