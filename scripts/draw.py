"""Drawing helpers in the brand's colours and font (scripts/brand.py, fonts/)."""
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import brand as T  # noqa: E402

_fonts = {}


def font(size, weight="SemiBold"):
    key = (size, weight)
    if key not in _fonts:
        _fonts[key] = ImageFont.truetype(T.FONT[weight], size)
    return _fonts[key]


def text(img, xy, s, size=28, color=T.TEXT, weight="SemiBold", bg=None, pad=8):
    """Draw text on a BGR image with Pillow. With bg, a filled label box behind it."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    f = font(size, weight)
    x, y = xy
    l, t, r, b = d.textbbox((x, y), s, font=f)
    if bg is not None:
        d.rectangle((l - pad, t - pad, r + pad, b + pad), fill=bg)
    d.text((x, y), s, font=f, fill=color)
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    return r + pad, b + pad


def step_label(img, n, s, size=30):
    """The numbered panel label used in the series' pipeline explainers: a dark box, the
    number in the accent colour, then the step name."""
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    fb, fs = font(size, "ExtraBold"), font(size, "SemiBold")
    x, y, pad = 14, 12, 10
    nw = d.textlength(str(n), font=fb)
    sw = d.textlength(s, font=fs)
    d.rectangle((x, y, x + pad * 3 + nw + sw, y + size + pad * 2), fill=T.BG)
    d.text((x + pad, y + pad - 2), str(n), font=fb, fill=T.WARN)
    d.text((x + pad * 2 + nw, y + pad - 2), s, font=fs, fill=T.TEXT)
    img[:] = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def boxes(img, b, color, thick=2):
    for x1, y1, x2, y2 in np.asarray(b).astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), T.bgr(color), thick, cv2.LINE_AA)


def fill(img, b, color, alpha=0.35, thick=3, hatch=False):
    """Translucent filled boxes with a solid outline (gaps)."""
    over = img.copy()
    for x1, y1, x2, y2 in np.asarray(b).astype(int):
        cv2.rectangle(over, (x1, y1), (x2, y2), T.bgr(color), -1)
    img[:] = cv2.addWeighted(over, alpha, img, 1 - alpha, 0)
    for x1, y1, x2, y2 in np.asarray(b).astype(int):
        cv2.rectangle(img, (x1, y1), (x2, y2), T.bgr(color), thick, cv2.LINE_AA)
        if hatch:
            for k in range(x1 - (y2 - y1), x2, 14):
                p1 = (max(k, x1), y2 - max(0, x1 - k))
                q = k + (y2 - y1)
                p2 = (min(q, x2), y1 + max(0, q - x2))
                cv2.line(img, p1, p2, T.bgr(color), 1, cv2.LINE_AA)


ROW_COLOURS = [T.ACCENT_LINE, T.TEXT]


def rows(img, rows_, b, tilt, thick=3):
    """Each shelf row as a line along its products' bottom edges, in a colour per row, and
    its boxes outlined in the same colour."""
    for k, r in enumerate(rows_):
        c = ROW_COLOURS[k % len(ROW_COLOURS)]
        rb = b[r.idx]
        boxes(img, rb, c, 2)
        x0, x1 = rb[:, 0].min(), rb[:, 2].max()
        cx = (rb[:, 0] + rb[:, 2]) / 2
        off = np.median(rb[:, 3] - tilt * cx)
        p1 = (int(x0), int(off + tilt * x0))
        p2 = (int(x1), int(off + tilt * x1))
        cv2.line(img, p1, p2, T.bgr(c), thick + 2, cv2.LINE_AA)
