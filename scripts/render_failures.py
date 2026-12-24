"""The two ways the gap finder fails, from the blind audit of the trained detector's gaps
(results/gaps-audit/audit-3.csv): gaps it reports that both raters called not empty, and empty
slots its emptiness check rejects that both raters called empty. Brand v4 (scripts/look.py):
a reported gap wears the red alert box it has everywhere else, a missed slot a lime one.

    python scripts/render_failures.py --out images/failure-types.jpg

clips.py uses card() for the same tiles, one group at a time, in every video shape.
"""
import argparse
import csv
import os
import sys

import cv2
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402
from look import F, T, typo  # noqa: E402
import layouts as L  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FALSE = [(14, "Pillar"), (24, "Fridge-door frame"), (66, "Dark packaging")]
MISSED = [(34, "Pusher slot"), (47, "Empty tray")]   # the only two both raters called empty
GROUPS = {"false": ("Reported, but not empty", "not empty", FALSE, F.ALERT),
          "missed": ("Empty, but not reported", "not reported", MISSED, F.LIME)}


def audit(path=None):
    path = path or os.path.join(ROOT, "results/gaps-audit/audit-3.csv")
    return {r[0]: r for r in csv.reader(x for x in open(path) if not x.startswith("#"))}


def crop(i, colour, w, h, data, rows):
    """Audit gap i cut from its photo to w x h, the gap in its box."""
    r = rows[str(i)]
    img = cv2.imread(os.path.join(os.path.expanduser(data), "images", r[1]))
    x1, y1, x2, y2 = map(float, r[3:7])
    s = max((x2 - x1) * 3 / w, (y2 - y1) * 2.2 / h)
    s = min(s, img.shape[1] / w, img.shape[0] / h)          # stay inside the photo
    cw, ch = w * s, h * s
    X = min(max(0, (x1 + x2 - cw) / 2), img.shape[1] - cw)
    Y = min(max(0, (y1 + y2 - ch) / 2), img.shape[0] - ch)
    c = LK.pil(img[int(Y):int(Y + ch), int(X):int(X + cw)]).resize((w, h), Image.LANCZOS)
    o = F.Overlay(c, s=max(w, h) / 1600 * 2.4)
    o.box(LK.xywh([(x1 - X) / s, (y1 - Y) / s, (x2 - X) / s, (y2 - Y) / s]), colour)
    return o.render()


def put(d, xy, s, weight, size, fill=T.TEXT, key=None):
    w = typo.put(d, xy, s, weight, size, fill, anchor="la", spans=typo.key_spans(s, key, T.ACCENT))
    a, b = typo.font(weight, size).getmetrics()
    return (xy[0], xy[1], xy[0] + w, xy[1] + a + b), fill, size, weight


def card(kind, size, area, ground, data, title=64, name=34):
    """One group on a brand ground: tiles side by side when the area is wide, stacked with
    their names beside them when it is tall. area: x0, y0, x1, y1 every mark stays inside."""
    head, key, items, colour = GROUPS[kind]
    c = T.ground(size, ground, seed=LK.SEED)
    g0, d = c.copy(), ImageDraw.Draw(c)
    x0, y0, x1, y1 = area
    texts = [put(d, (x0, y0), head, "ExtraBold", title, key=key)]
    rows, top = audit(), y0 + round(title * 1.7)
    n, g = len(items), 24
    if x1 - x0 > y1 - y0:
        w = (x1 - x0 - g * (n - 1)) // n
        h = min(y1 - top - round(name * 2), round(w * 1.25))
        for k, (i, label) in enumerate(items):
            x = x0 + k * (w + g)
            c.paste(crop(i, colour, w, h, data, rows), (x, top))
            texts.append(put(d, (x, top + h + 14), label, "Bold", name))
    else:
        h = (y1 - top - g * (n - 1)) // n
        w = round((x1 - x0) * 0.56)
        for k, (i, label) in enumerate(items):
            y = top + k * (h + g)
            c.paste(crop(i, colour, w, h, data, rows), (x0, y))
            words = label.split(" ") if typo.width(label, "Bold", name) > x1 - x0 - w - 32 else [label]
            for j, ln in enumerate(words):
                texts.append(put(d, (x0 + w + 32, y + h // 2 - round(name * 0.65 * len(words)) + j * round(name * 1.25)), ln, "Bold", name))
    L.text_ok(g0, texts, "failures " + kind)
    return c


def both(data, W=1600, H=1560):
    """The README picture: the two groups one above the other."""
    c = T.ground((W, H), "low", seed=LK.SEED)
    g0, d = c.copy(), ImageDraw.Draw(c)
    rows, m, g, texts = audit(), 56, 24, []
    w = (W - 2 * m - 2 * g) // 3
    h, y = 540, 44
    for kind in ("false", "missed"):
        head, key, items, colour = GROUPS[kind]
        texts.append(put(d, (m, y), head, "ExtraBold", 54, key=key))
        for k, (i, label) in enumerate(items):
            x = m + k * (w + g)
            c.paste(crop(i, colour, w, h, data, rows), (x, y + 90))
            texts.append(put(d, (x, y + 90 + h + 12), label, "Bold", 34))
        y += 90 + h + 100
    L.text_ok(g0, texts, "failures")
    T.paste_mark(c, W - m, H - m, side="r")
    return c


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    both(a.data).save(a.out, quality=88)
    print("wrote", a.out)
