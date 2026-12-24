"""The shelf scenes in the author's brand (petrol and copper), for every renderer in scripts/.
It needs the author's private brand files, so render_*.py, clips.py, film.py and brand_photos.py
run only on the author's machine. No step of the guide uses them; show_gaps.py needs none of it.

Footage marks come from the brand files' fine.Overlay, type and grounds from its typo and
tokens (STUDIO points at their folder). One meaning per mark:

  product (counted)          azure box, fine's default
  shelf row                  rows alternate azure and bone: the row's boxes and a 6 px line
                             along their bottom edges
  candidate space            an aqua zone: an area, a solid band inside its edge, a fading tint
  rejected (looks busy)      bone corner ticks: seen, nothing to report
  kept (looks empty)         the alert: a red box at 1.5 x the stroke. A kept gap is what the
                             app reports as out of stock (MQTT shelf/out_of_stock), so it is
                             the one thing in red

Labels are ink plates with bone text. Copper never goes on footage; it marks the key word or
number on a brand ground only.
"""
import os
import sys

import cv2
import numpy as np
from PIL import Image

STUDIO = os.environ.get("STUDIO", os.path.expanduser("~/Projects/studio"))
sys.path.insert(0, os.path.join(STUDIO, "brand"))
import fine as F  # noqa: E402
import tokens as T  # noqa: E402
import typo  # noqa: E402

ROWS = (F.AZURE, F.SEEN)
PRODUCT, CANDIDATE, REJECTED, KEPT = F.AZURE, F.ZONE, F.SEEN, F.ALERT


def pil(bgr):
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))


def cv(img):
    return cv2.cvtColor(np.asarray(img.convert("RGB")), cv2.COLOR_RGB2BGR)


def xywh(b):
    x1, y1, x2, y2 = (float(v) for v in b[:4])
    return x1, y1, x2 - x1, y2 - y1


def outline(o, b, col, px=F.HAIR):
    x1, y1, x2, y2 = (float(v) for v in b[:4])
    o.path([(x1, y1), (x2, y1), (x2, y2), (x1, y2), (x1, y1)], col, px)


def products(o, b, col=PRODUCT, thin=False):
    """Counted boxes; thin=True draws them as hairlines, for photos where the products are
    the context and the gaps the subject (the red box then stays the strongest stroke)."""
    for bb in b:
        if thin:
            outline(o, bb, col)
        else:
            o.box(xywh(bb), col)


def ticks(o, b, col=REJECTED, frac=0.28, px=F.HAIR * 1.25):
    """Seen, nothing to report: four short corner ticks (fine's own ticks are for people).
    Where the products are bone hairlines too (render_rule.py), pass px=F.LINE and a longer
    arm so the ticks cannot be read as one more product box."""
    x1, y1, x2, y2 = (float(v) for v in b[:4])
    t = frac * min(x2 - x1, y2 - y1)
    for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1), (x2, y2, -1, -1), (x1, y2, 1, -1)):
        o.path([(cx + dx * t, cy), (cx, cy), (cx, cy + dy * t)], col, px)


def rows(o, b, row_idx, tilt=0.0, thin=False):
    """Each row's boxes in its colour and its shelf line along the products' bottoms."""
    for k, idx in enumerate(row_idx):
        col = ROWS[k % len(ROWS)]
        rb = np.asarray(b, np.float32)[idx]
        products(o, rb, col, thin)
        cx = (rb[:, 0] + rb[:, 2]) / 2
        off = float(np.median(rb[:, 3] - tilt * cx))
        x0, x1 = float(rb[:, 0].min()), float(rb[:, 2].max())
        o.path([(x0, off + tilt * x0), (x1, off + tilt * x1)], col, F.LINE)


def candidates(o, gaps):
    for x1, y1, x2, y2 in (g[:4] for g in gaps):
        o.zone([(x1, y1), (x2, y1), (x2, y2), (x1, y2)])


def verdicts(o, kept, rejected, zoned=False):
    """Kept gaps as the red box, rejected ones as bone ticks. zoned=True: each rejected space
    stays the aqua candidate zone with heavy ticks on it (for photos whose products are bone
    hairlines, where light ticks alone get lost among them)."""
    for g in rejected:
        if zoned:
            candidates(o, [g])
            ticks(o, g, frac=0.35, px=F.LINE)
        else:
            ticks(o, g)
    for g in kept:
        o.box(xywh(g), KEPT)


def label(o, parts, size=F.LABEL, x=None, y=None):
    """A fixed ink plate, top-left by default. parts: text or fine's (text, weight, colour)."""
    e = F.EDGE * o.s
    o.chip(e if x is None else x, e if y is None else y, parts, size=size, fixed=True, under=True)


def label_clear(o, alts, size, avoid=(), order=("tl", "bl", "tr", "br"), first=None):
    """A fixed ink plate where it covers none of the rects in avoid (x1, y1, x2, y2 in frame
    px: the gaps and zones a step draws, and anything laid over the frame later). alts: the
    label's wordings, longest first; each is tried in every corner (top-left, bottom-left,
    top-right, bottom-right) before a shorter one. first: the (wording, corner) the last video
    frame used, tried before all others, so a plate only moves when a box comes under it.
    With nothing clear it takes the place that covers least. Returns the (wording, corner)."""
    e = F.EDGE * o.s
    px = round(size * o.s)
    pad = F.BOX * 1.5 * o.s + 4
    W, H = o.W, o.H

    def rect(ai, c):
        w, h, *_ = o._size(o._parts(alts[ai]), px, None)
        x = e if c[1] == "l" else W - e - w
        y = e if c[0] == "t" else H - e - h
        return x, y, w, h

    def cover(t):
        x, y, w, h = rect(*t)
        tot = 0.0
        for g in avoid:
            x1, y1, x2, y2 = (float(v) for v in g[:4])
            ix = min(x + w, x2 + pad) - max(x, x1 - pad)
            iy = min(y + h, y2 + pad) - max(y, y1 - pad)
            tot += max(0.0, ix) * max(0.0, iy)
        return tot
    tries = [(ai, c) for ai in range(len(alts)) for c in order]
    if first in tries:
        tries.remove(first)
        tries.insert(0, first)
    t = next((t for t in tries if cover(t) == 0), None) or min(tries, key=cover)
    x, y, _, _ = rect(*t)
    o.chip(x, y, alts[t[0]], size=size, fixed=True, under=True)
    return t


def scale_boxes(b, k):
    return [[v * k for v in g[:4]] for g in b]


SEED = 6                     # the project's ground seed: one for all its images (media/brand.json too)


def footer(img, pad=None):
    """A composite of photos on ink gets a thin strip of the bar ground under it with the
    corner mark at its right end, so the mark never sits on a photo."""
    W, H = img.size
    mh, _ = T.mark_size(W, H)
    pad = pad or max(10, round(0.4 * mh))
    band = round(mh + 2 * pad)
    out = Image.new("RGB", (W, H + band), T.INK)
    out.paste(img, (0, 0))
    out.paste(T.ground((W, band), "bar", seed=SEED), (0, H))
    T.paste_mark(out, W - pad - 6, H + band - pad, side="r", h=mh)
    return out
