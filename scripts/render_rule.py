"""The gap rule on whole shelf photos, side by side (brand v4, scripts/look.py): each shelf
row's boxes and shelf line in azure and bone in turn, the candidate gaps that failed the
emptiness check as aqua zones with heavy bone corner ticks, and the gaps kept as the red
alert box. Rows are hairlines here: the gaps are the subject.
Boxes come from SKU-110K's labels (--gt) or from a detection JSON (--det).

    python scripts/render_rule.py --gt --names test_1103.jpg test_1189.jpg test_760.jpg \
        --out images/rule-on-labels.jpg
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402
from look import F, T  # noqa: E402
from shelf import all_gaps, check_empty, find_gaps  # noqa: E402
from sku import load_split  # noqa: E402

STROKE = 1.5                 # fine's strokes x this on a 650 px wide photo: 1.3 px hairlines, a 4.7 px alert box


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--gt", action="store_true")
    ap.add_argument("--det")
    ap.add_argument("--empty-thr", type=float, default=0.047)
    ap.add_argument("--height", type=int, default=900)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = os.path.expanduser(a.data)
    src = load_split(data, "test") if a.gt else {k: np.array(v, np.float32).reshape(-1, 5)[:, :4]
                                                for k, v in json.load(open(a.det))["detections"].items()}
    tiles = []
    for n in a.names:
        img = cv2.imread(os.path.join(data, "images", n))
        b = src[n]
        rows, tilt = find_gaps(b)
        rej = check_empty(img, rows, a.empty_thr)
        kept = all_gaps(rows)
        k = a.height / img.shape[0]
        v = LK.pil(img).resize((round(img.shape[1] * k), a.height), Image.LANCZOS)
        o = F.Overlay(v, s=v.width / 1600 * STROKE)
        bk = np.asarray(b, np.float32) * k
        LK.rows(o, bk, [r.idx for r in rows], tilt, thin=True)
        LK.verdicts(o, LK.scale_boxes([g.box for g in kept], k), LK.scale_boxes([g.box for g in rej], k), zoned=True)
        size = 24 / o.s                    # 24 px plates whatever the photo's width
        e = F.EDGE * o.s
        LK.label(o, [(f"{len(b)}", "Bold", T.TEXT), ("products,", "SemiBold", T.TEXT),
                     (f"{len(rows)}", "Bold", T.TEXT), ("rows", "SemiBold", T.TEXT)], size, e, e)
        LK.label(o, [(f"{len(kept)}", "Bold", T.TEXT), ("gaps kept,", "SemiBold", T.TEXT),
                     (f"{len(rej)}", "Bold", T.TEXT), ("rejected", "SemiBold", T.TEXT)], size, e, e + 44)
        tiles.append(o.render())
        print(n, len(b), "boxes", len(rows), "rows", len(kept), "kept", len(rej), "rejected")
    g = 10
    W = sum(t.width for t in tiles) + g * (len(tiles) + 1)
    canvas = Image.new("RGB", (W, a.height + 2 * g), T.INK)
    x = g
    for t in tiles:
        canvas.paste(t, (x, g))
        x += t.width + g
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    LK.footer(canvas).save(a.out, quality=88)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
