"""Colors, fonts and the corner mark for what draw.py and show_gaps.py draw."""
import os

BG = (10, 11, 13)
PANEL = (20, 22, 26)
CARD = (30, 34, 43)
CARD_OURS = (46, 47, 52)
CHIP = (56, 62, 76)
LINE = (48, 52, 60)
ARROW = (104, 111, 124)
OURS_LINE = (150, 154, 162)
TEXT = (242, 243, 245)
TEXT_2 = (150, 156, 166)
ACCENT = (50, 83, 220)        # #3253DC
ACCENT_LINE = (110, 140, 255)
ACCENT_GLOW = (34, 50, 104)
OK = (52, 211, 132)
WARN = (255, 178, 36)
ALERT = (240, 52, 58)
ALERT_FILL = (178, 24, 32)

FONT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "fonts")
FONT = {w: os.path.join(FONT_DIR, f"Montserrat-{w}.ttf")
        for w in ("Regular", "Medium", "SemiBold", "Bold", "ExtraBold")}


def bgr(rgb):
    """OpenCV wants BGR."""
    return rgb[2], rgb[1], rgb[0]


def hexcode(rgb):
    return "#%02X%02X%02X" % rgb


LOGO_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "brand", "logo")


def paste_logo(img, cx, top, size, alpha=1.0):
    """The white mark on a Pillow RGB image, centred on x=cx, its top at y=top, size px square."""
    from PIL import Image
    mark = Image.open(os.path.join(LOGO_DIR, "sam-mark-white-512.png")).convert("RGBA").resize((size, size), Image.LANCZOS)
    if alpha < 1.0:
        mark.putalpha(mark.getchannel("A").point(lambda a: round(a * max(0.0, alpha))))
    img.paste(mark, (round(cx - size / 2), round(top)), mark)
    return img


def paste_bug(img, frac=0.035, alpha=0.35, margin=0.03, right=None, bottom=None):
    """The corner mark: height frac of the frame height at alpha. Default bottom-right with a
    margin; right/bottom move its corner (the 9:16 safe zone)."""
    W, H = img.size
    mark_h = frac * H
    size = round(mark_h / 0.8935)            # the PNG is square, the mark 89.35 % of its side
    mark_w = mark_h * 104 / 117.779
    r = right if right is not None else W - margin * H
    b = bottom if bottom is not None else H - margin * H
    return paste_logo(img, r - mark_w / 2, b - mark_h - (size - mark_h) / 2, size, alpha)


def mark(bgr):
    """Put the corner mark on a still: 3.5 % of the image
    height (at least 24 px) at 35 % white, bottom-right. If that corner is a flat dark band
    it goes there; otherwise the image gets a thin footer band on BG, so
    the mark never sits on a photo. Takes and returns an OpenCV BGR image."""
    import cv2
    import numpy as np
    from PIL import Image
    H, W = bgr.shape[:2]
    mh = max(24.0, 0.035 * H)
    pad = max(10, round(0.012 * H))
    mw = mh * 104 / 117.779
    x2, y2 = W - pad, H - pad
    corner = bgr[int(y2 - mh - pad):H, int(x2 - mw - pad):W]
    if corner.std() < 6 and corner.mean() < 40:
        out = bgr.copy()
    else:
        band = round(mh + 2 * pad)
        out = np.empty((H + band, W, 3), np.uint8)
        out[:H] = bgr
        out[H:] = (BG[2], BG[1], BG[0])
        y2 = H + band - pad
    im = Image.fromarray(cv2.cvtColor(out, cv2.COLOR_BGR2RGB))
    size = round(mh / 0.8935)
    paste_logo(im, x2 - mw / 2, y2 - mh - (size - mh) / 2, size, 0.35)
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)


if __name__ == "__main__":
    # stamp finished stills in place: python scripts/brand.py --mark a.jpg b.jpg
    import sys
    import cv2
    assert sys.argv[1] == "--mark", "usage: brand.py --mark FILE..."
    for f in sys.argv[2:]:
        cv2.imwrite(f, mark(cv2.imread(f)), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print("marked", f)
