"""Photo beside the planogram the system derives from it (brand v4, scripts/look.py): each
shelf row as a strip of product facings (haze bars) and empty slots (the alert: a red frame over a
red tint, and the row's count of them in red, "2 empty"),
laid out left to right as on the shelf, on the brand's low ground. The photo carries the
products as azure hairlines and the kept gaps as the red alert box.

    python scripts/render_planogram.py --image test_1666.jpg --det results/det/test.json \
        --out results/planogram-test_1666.png
With --gt the boxes come from SKU-110K's labels instead of the detector.
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402
from look import F, T, typo  # noqa: E402
import layouts as L  # noqa: E402
from shelf import check_empty, find_gaps  # noqa: E402
from sku import load_split  # noqa: E402

SIZE = (1920, 1080)


def put(d, xy, s, weight, size, fill=T.TEXT, key=None):
    w = typo.put(d, xy, s, weight, size, fill, anchor="la", spans=typo.key_spans(s, key, T.ACCENT))
    a, b = typo.font(weight, size).getmetrics()
    return (xy[0], xy[1], xy[0] + w, xy[1] + a + b), fill, size, weight


def draw_rows(c, d, rows, boxes, x0, x1, top, bot, name_w, name=24, plate=False, upto=None):
    """The planogram itself: a strip per shelf row between x0 and x1, on hairlines. plate: a
    row's count of empty slots on a solid red plate, for grounds too light for red words."""
    texts = []
    if not rows:
        return texts
    lo = min(boxes[r.idx, 0].min() for r in rows)
    hi = max(boxes[r.idx, 2].max() for r in rows)
    gx0 = x0 + name_w
    rh = min(120, (bot - top) / len(rows))
    sx = (x1 - gx0) / (hi - lo)
    for k, r in enumerate(rows[:upto]):
        y = int(top + k * rh)
        h = int(rh * (0.66 if rh > 70 else 0.8))
        d.line([(x0, y + h + (rh - h) // 2), (x1, y + h + (rh - h) // 2)], fill=T.LINE, width=2)
        mid = y + h // 2
        if r.gaps and plate:
            d.rectangle((x0, mid - 20, x0 + name_w - 18, mid + 20), fill=T.ALERT_FILL)
            typo.put(d, (x0 + 8, mid), f"{len(r.gaps)} empty", "Bold", name, T.TEXT, anchor="lm")
        elif r.gaps and rh > 70:   # the alert state, by color and word: the row's count of empty slots in red
            texts.append(put(d, (x0, mid - 31), f"Row {k + 1}", "Bold", name, T.TEXT))
            texts.append(put(d, (x0, mid + 1), f"{len(r.gaps)} empty", "Bold", name, T.ALERT))
        elif r.gaps:
            texts.append(put(d, (x0, mid - name * 0.62), f"{len(r.gaps)} empty", "Bold", name, T.ALERT))
        else:
            texts.append(put(d, (x0, mid - name * 0.62), f"Row {k + 1}", "SemiBold", name, T.TEXT if plate else T.TEXT_2))
        for i in r.idx:
            a, z = int(gx0 + (boxes[i, 0] - lo) * sx), int(gx0 + (boxes[i, 2] - lo) * sx)
            d.rectangle((a + 1, y + 6, max(a + 2, z - 1), y + h - 6), fill=T.HAZE)
        for g in r.gaps:   # an empty slot: red at the band alpha behind a 4 px red frame
            a, z = int(gx0 + (g.x1 - lo) * sx), int(gx0 + (g.x2 - lo) * sx)
            tint = Image.new("RGB", (z - a, h - 4), T.ALERT)
            c.paste(Image.blend(c.crop((a, y + 2, z, y + h - 2)), tint, T.BAND_ALPHA["alert"]), (a, y + 2))
            d.rectangle((a, y + 2, z, y + h - 2), outline=T.ALERT, width=4)
    return texts


def render(img, boxes, title_note="", empty_thr=0.047, size=SIZE, area=None, ground="low", mark=True, upto=None):
    """The card. Wide: photo left, planogram right. Tall: title, photo, planogram. area: the
    box (x0, y0, x1, y1) every mark stays inside (the 9:16 safe zone); default a 64 px margin.
    upto: draw only the first rows, in the photo and the planogram (the clip adds them one by one)."""
    W, H = size
    rows, tilt = find_gaps(boxes)
    if empty_thr > 0:
        check_empty(img, rows, empty_thr)   # only the empty-looking gaps count as empty slots
    gaps = [g for r in rows for g in r.gaps]
    c = T.ground((W, H), ground, seed=LK.SEED)
    g0 = c.copy()
    m = 64
    x0, y0, x1, y1 = area or (m, m, W - m, H - m)
    tall = y1 - y0 > x1 - x0
    s = (min((x1 - x0) / img.shape[1], (y1 - y0) * 0.5 / img.shape[0]) if tall
         else min((x1 - x0) * 0.45 / img.shape[1], (y1 - y0) / img.shape[0]))
    ph = LK.pil(img).resize((int(img.shape[1] * s), int(img.shape[0] * s)), Image.LANCZOS)
    o = F.Overlay(ph, s=ph.width / 1600 * 1.5)
    seen = np.asarray(boxes, np.float32) if upto is None else np.asarray(boxes, np.float32)[np.concatenate([r.idx for r in rows[:upto]])]
    LK.products(o, seen * s, thin=True)
    LK.verdicts(o, LK.scale_boxes([g.box for r in rows[:upto] for g in r.gaps], s), [])
    ph = o.render()
    title, sub = "Planogram from the photo", f"{len(rows)} shelf rows, {len(boxes)} facings, {len(gaps)} empty slots{title_note}"
    d = ImageDraw.Draw(c)
    if tall:
        px, py, tx, ty = (x0 + x1 - ph.width) // 2, y0 + 140, x0, y0
        rx0, top, bot = x0, py + ph.height + 30, y1
    else:
        px, py = x0, (y0 + y1 - ph.height) // 2
        tx, ty = x0 + ph.width + 72, py - 6
        rx0, top, bot = tx, ty + 152, y1 - 56
    c.paste(ph, (px, py))
    d.rectangle((px - 1, py - 1, px + ph.width, py + ph.height), outline=T.LINE, width=1)
    ts = 56
    while typo.width(title, "ExtraBold", ts) > x1 - tx:
        ts -= 2
    texts = [put(d, (tx, ty), title, "ExtraBold", ts, key="Planogram"),
             put(d, (tx, ty + 74), sub, "SemiBold", 26, T.TEXT_2)]
    big = size != SIZE                      # the videos: larger names, read on a phone
    texts += draw_rows(c, d, rows, boxes, rx0, x1, top, bot, 160 if big else 130, 30 if big else 24, plate=big, upto=upto)
    L.text_ok(g0, texts, "planogram")
    if mark:
        T.paste_mark(c, W - m, H - m + 24, "r")
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--image", required=True)
    ap.add_argument("--det")
    ap.add_argument("--gt", action="store_true")
    ap.add_argument("--split", default="test")
    ap.add_argument("--empty-thr", type=float, default=0.047, help="0 shows every candidate gap")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = os.path.expanduser(a.data)
    img = cv2.imread(os.path.join(data, "images", a.image))
    if a.gt:
        boxes, note = load_split(data, a.split)[a.image], " (labels)"
    else:
        boxes = np.array(json.load(open(a.det))["detections"][a.image], np.float32).reshape(-1, 5)[:, :4]
        note = ""
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    render(img, boxes, note, a.empty_thr).save(a.out, quality=90)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
