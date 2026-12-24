"""Photos for the brand covers (drawn by the author's own tools): frame 300
of the demo clip (six SKU-110K test photos, run on the board, rows and gaps from
results/npu/shelves6_cloud_npu.jsonl), cropped to the size the layout asks for, with the
overlay drawn for that crop: the products in azure, the kept gaps as red alert boxes and
one alert chip on the widest. The clip is SHELF_CLIP (default ~/Datasets/sku110k/clips/shelves6.mp4)."""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402
from look import F  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLIP = os.environ.get("SHELF_CLIP", os.path.expanduser("~/Datasets/sku110k/clips/shelves6.mp4"))
FRAMES = os.path.join(HERE, "results/npu/shelves6_cloud_npu.jsonl")
FRAME = 300


def _scene():
    rec = next(r for r in map(json.loads, open(FRAMES)) if r["frame"] == FRAME)
    cap = cv2.VideoCapture(CLIP)
    cap.set(cv2.CAP_PROP_POS_FRAMES, FRAME)
    ok, frame = cap.read()
    assert ok, CLIP
    return LK.pil(frame), rec


def thumb(w, h, zoom=1.12):
    frame, rec = _scene()
    k = max(w / frame.width, h / frame.height) * zoom
    big = frame.resize((round(frame.width * k), round(frame.height * k)), Image.LANCZOS)
    b = np.array(rec["boxes"], np.float32).reshape(-1, 5)[:, :4] * k
    gaps = LK.scale_boxes(rec["gaps"], k)
    wide = max(gaps, key=lambda g: g[2] - g[0])
    cx, cy = (wide[0] + wide[2]) / 2, (wide[1] + wide[3]) / 2
    x0 = int(min(max(0, cx - 0.55 * w), big.width - w))
    y0 = int(min(max(0, cy - 0.62 * h), big.height - h))
    o = F.Overlay(big, window=(x0, y0, x0 + w, y0 + h), s=max(w, h) / 1600 * 1.3)
    LK.products(o, b, thin=True)
    LK.verdicts(o, gaps, [])
    o.chip(wide[0], wide[1], [("Out of stock", "Bold", F.INK)], solid=F.ALERT, size=F.HEAD, box=LK.xywh(wide))
    return o.render()


if __name__ == "__main__":
    thumb(int(sys.argv[1]), int(sys.argv[2])).save(sys.argv[3])
