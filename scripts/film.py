"""What every clip and the launch video are drawn with (scripts/clips.py puts them together):
the board's log of the demo clip, the four frame shapes, and the scenes: live, step, plan,
fools, numbers and outro. Brand v4 (scripts/look.py). Boxes, rows, gaps and alerts come from
the board's own log; the alert timing is replayed with scripts/alerts.py and checked against
the board's events.jsonl. Numbers on the cards are read from results/claims.tsv.
"""
import json
import os
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402
from look import F, T, typo  # noqa: E402
import layouts as L  # noqa: E402
import render_failures as RF  # noqa: E402
import render_planogram as RP  # noqa: E402
from alerts import GapTracker, frame_gaps  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FPS, SEG = 30, 120
REPO = "github.com/SamuelAlexander/dragonwing-shelf-monitor"
# canvas; the footage's box (x, y, w, h); the list's box beside or under it; the box every
# card's words stay in; the ground
SHAPES = {
    "16x9": dict(size=(1920, 1080), foot=(0, 0, 1440, 1080), side=(1476, 44, 1884, 1036), area=(120, 90, 1800, 990), ground="lap"),
    "4x3": dict(size=(1440, 1080), foot=(0, 0, 1440, 1080), side=None, area=(90, 80, 1350, 1000), ground="lap"),
    "4x5": dict(size=(1080, 1350), foot=(0, 0, 1080, 810), side=(48, 846, 1032, 1302), area=(60, 80, 1020, 1270), ground="tall"),
    "9x16": dict(size=(1080, 1920), foot=(60, 330, 880, 660), side=(60, 1022, 940, 1470), area=(60, 230, 940, 1470), ground="tall"),
}
STEPS = [("Find every product", "products"), ("Group them into rows", "rows"),
         ("Spaces a product wide", "spaces"), ("Keep the empty ones", "empty")]
SOURCE = "SKU-110K test photos, run on the board"


def claim(cid):
    """A number as the README states it: its row in results/claims.tsv."""
    for line in open(os.path.join(ROOT, "results/claims.tsv")):
        p = line.rstrip("\n").split("\t")
        if p[0] == cid:
            return p[1]
    raise KeyError(cid)


class Run:
    """The board's log of the clip, each kept gap with its hold time and whether it alerted."""

    def __init__(self, frames, events, clip):
        self.recs = [json.loads(x) for x in open(frames)]
        self.cap, self.at = cv2.VideoCapture(clip), -1
        trk, self.state, self.alerts = GapTracker(), [], []
        for r in self.recs:
            t = r["pts"] / 1e9
            if r["frame"] % SEG == 0:            # another shelf photo: the board ran with --cut-every 120
                trk.cut()
            gaps = frame_gaps(r)
            for tr in trk.update(t, gaps):
                self.alerts.append(dict(frame=r["frame"], t=t, row=tr.row, slots=tr.slots, box=tr.box))
            by = {tr.box: tr for tr in trk.tracks if tr.last == t}
            self.state.append([(g["box"], t - by[g["box"]].first, by[g["box"]].fired) for g in gaps if g["box"] in by])     # a second row's copy of a gap has no timer
        ev = [json.loads(x) for x in open(events)]
        assert [(e["frame"], e["row"]) for e in ev] == [(a["frame"], a["row"]) for a in self.alerts], "replay differs from the board"

    def frame(self, i):
        if i != self.at + 1:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
        ok, f = self.cap.read()
        assert ok, i
        self.at = i
        return LK.pil(f)


def put(d, xy, s, weight, size, fill=T.TEXT, key=None, anchor="lc"):
    typo.put(d, xy, s, weight, size, fill, anchor=anchor, spans=typo.key_spans(s, key, T.ACCENT))


def fit(s, weight, size, width):
    while typo.width(s, weight, size) > width and size > 18:
        size -= 1
    return size


def wrap(s, weight, size, width):
    lines, cur = [], ""
    for w in s.split():
        if cur and typo.width(cur + " " + w, weight, size) > width:
            lines.append(cur)
            cur = w
        else:
            cur = (cur + " " + w).strip()
    return lines + [cur]


class Film:
    def __init__(self, shape, run):
        self.sh, self.run, self.shape = SHAPES[shape], run, shape
        self.W, self.H = self.sh["size"]
        self.bg = T.ground((self.W, self.H), "low" if self.H < self.W else "tall", seed=LK.SEED)
        self.thumbs, self.ground = {}, None

    # ---- the footage and what sits on it
    def overlay(self, img):
        x, y, w, h = self.sh["foot"]
        # finer strokes than a full-width frame would get on a small panel would vanish on a phone
        return F.Overlay(img, s=max(w / 1600 * 1.15, 0.8))

    def base(self):
        return self.bg.copy()

    def place(self, c, img, corner="br"):
        x, y, w, h = self.sh["foot"]
        c.paste(img, (x, y))
        if self.shape == "9x16":
            put(ImageDraw.Draw(c), (60, 246), "Find the empty slots", "ExtraBold", 60, key="empty slots")
            T.paste_mark(c, 60, 1480, side="l")
        elif self.shape == "4x5":
            T.paste_mark(c, self.W - 48, self.H - 40, side="r")
        elif self.shape == "4x3":
            T.paste_bug(c, alpha=0.6, corner=corner)      # 0.35 is lost over the packs at GIF size
        else:
            T.paste_mark(c, self.W - 36, self.H - 40, side="r")
        return c

    def live(self, i, shelf):
        """Clip frame i; shelf: its photo's place in the scene, from 1."""
        r = self.run
        x, y, w, h = self.sh["foot"]
        img = r.frame(i).resize((w, h), Image.LANCZOS)
        k = w / 1440
        o = self.overlay(img)
        b = np.array(r.recs[i]["boxes"], np.float32).reshape(-1, 5)[:, :4] * k
        LK.products(o, b, thin=True)
        st = [([v * k for v in box], held, fired) for box, held, fired in r.state[i]]
        for box, held, fired in st:
            o.box(LK.xywh(box), F.ALERT if fired else F.WARN)
        size = F.HEAD if w >= 1080 else 30
        if st:
            wide = max(st, key=lambda s: (s[2], s[0][2] - s[0][0]))
            bx = LK.xywh(wide[0])
            if wide[2]:
                o.chip(bx[0], bx[1], [("Out of stock", "Bold", F.INK)], solid=F.ALERT, size=size, box=bx)
            else:
                o.chip(bx[0], bx[1], [("Checking", "Bold", F.WARN)], size=size, box=bx)
        c = self.base()
        self.place(c, o.render())
        mine = [(n, a) for n, a in enumerate(r.alerts) if a["frame"] <= i and a["frame"] // SEG == i // SEG]
        if self.sh["side"]:
            self.desk(c, mine, shelf, len(b))
        return c

    def thumb(self, n, w, h):
        if (n, w, h) not in self.thumbs:
            a = self.run.alerts[n]
            x1, y1, x2, y2 = a["box"]
            s = max((x2 - x1) / w, (y2 - y1) / h) * 1.5
            cap = cv2.VideoCapture(self.clip)
            cap.set(cv2.CAP_PROP_POS_FRAMES, a["frame"])
            f = LK.pil(cap.read()[1])
            cw, ch = min(w * s, f.width), min(h * s, f.height)
            X = min(max(0, (x1 + x2 - cw) / 2), f.width - cw)
            Y = min(max(0, (y1 + y2 - ch) / 2), f.height - ch)
            self.thumbs[(n, w, h)] = f.crop((int(X), int(Y), int(X + cw), int(Y + ch))).resize((w, h), Image.LANCZOS)
        return self.thumbs[(n, w, h)]

    def desk(self, c, mine, shelf, products):
        """The list the store staff would see: this shelf's alerts, newest on top."""
        x0, y0, x1, y1 = self.sh["side"]
        d = ImageDraw.Draw(c)
        put(d, (x0, y0 + 4), "Out of stock", "ExtraBold", 46)
        put(d, (x1, y0 + 4), str(len(mine)), "ExtraBold", 46, T.ACCENT, anchor="rc")
        put(d, (x0, y0 + 60), f"Shelf {shelf}, {products} products", "SemiBold", 26, T.TEXT_2)
        top, wide = y0 + 112, self.shape != "16x9"
        cols, g, ch = (2, 16, 104) if wide else (1, 14, 108)
        cw = (x1 - x0 - g * (cols - 1)) // cols
        room = cols * ((y1 - top - (60 if self.shape != "9x16" else 40) + g) // (ch + g))
        show = list(reversed(mine))[:room]
        for n, (idx, a) in enumerate(show):
            x, y = x0 + (n % cols) * (cw + g), top + (n // cols) * (ch + g)
            d.rectangle((x, y, x + cw, y + ch), fill=T.ALERT_FILL, outline=T.ALERT, width=2)
            c.paste(self.thumb(idx, 96, ch - 16), (x + 8, y + 8))
            put(d, (x + 120, y + 24), f"Row {a['row'] + 1}", "ExtraBold", 34)
            put(d, (x + 120, y + 66), f"{a['slots']:.1f} slots wide", "SemiBold", 24)
        if not mine:
            put(d, (x0, top + 8), "Waiting for a gap to stay 2 s", "SemiBold", fit("Waiting for a gap to stay 2 s", "SemiBold", 26, x1 - x0), T.TEXT_2)
        lines = wrap(SOURCE, "SemiBold", 20, x1 - x0 - (90 if self.shape != "9x16" else 0))
        for n, ln in enumerate(lines):
            put(d, (x0 + (90 if self.shape == "9x16" else 0), y1 - 26 * (len(lines) - n) + 8), ln, "SemiBold", 20, T.TEXT_2)

    def step(self, i, n):
        """Clip frame i with only step n (0-3) of the rule drawn on it, and the steps listed."""
        r, rec = self.run, self.run.recs[i]
        x, y, w, h = self.sh["foot"]
        k = w / 1440
        img = r.frame(i).resize((w, h), Image.LANCZOS)
        if n in (1, 2):
            img = ImageEnhance.Brightness(img).enhance(0.6 if n == 1 else 0.7)
        o = self.overlay(img)
        b = np.array(rec["boxes"], np.float32).reshape(-1, 5)[:, :4] * k
        gaps, rej = LK.scale_boxes(rec["gaps"], k), LK.scale_boxes(rec["rejected"], k)
        if n == 0:
            LK.products(o, b)
        elif n == 1:
            LK.rows(o, b, rec["row_idx"], rec["tilt"])
        elif n == 2:
            LK.candidates(o, gaps + rej)
        else:
            LK.verdicts(o, gaps, rej)
        cnt = [len(b), len(rec["row_idx"]), len(gaps) + len(rej), len(gaps)]
        if not self.sh["side"]:
            LK.label(o, [(str(n + 1), "ExtraBold", T.TEXT), (STEPS[n][0], "SemiBold", T.TEXT), (str(cnt[n]), "Bold", T.TEXT)], 40)
        c = self.base()
        self.place(c, o.render())
        if self.sh["side"]:
            x0, y0, x1, y1 = self.sh["side"]
            d = ImageDraw.Draw(c)
            tall = self.shape != "16x9"
            put(d, (x0, y0 + 4), "How it decides", "ExtraBold", 46, key="decides")
            sp = 92 if tall else 200
            for m, (name, unit) in enumerate(STEPS):
                yy = y0 + (92 if tall else 150) + m * sp
                on = m == n
                col = T.TEXT if on else T.HAZE
                put(d, (x0, yy), str(m + 1), "ExtraBold", 44, T.ACCENT if on else T.HAZE)
                put(d, (x0 + 52, yy + 4), name, "Bold", fit(name, "Bold", 34, x1 - x0 - (300 if tall else 52)), col)
                if m <= n:
                    s = f"{cnt[m]} {unit}"
                    if tall:
                        put(d, (x1, yy + 4), s, "Bold", 34, col, anchor="rc")
                    else:
                        put(d, (x0 + 52, yy + 56), s, "SemiBold", 34, col)
        return c

    # ---- the cards
    def card(self):
        if self.ground is None:                          # the same for every frame, and slow to draw
            self.ground = T.ground((self.W, self.H), self.sh["ground"], seed=LK.SEED)
        c = self.ground.copy()
        return c, ImageDraw.Draw(c), self.sh["area"]

    def mark(self, c):
        if self.shape == "9x16":
            T.paste_mark(c, 940, 1478, side="r")
        else:
            T.paste_mark(c, self.sh["area"][2], self.H - round(0.05 * self.H), side="r")
        return c

    def plan(self, data, det, name="test_1103.jpg", upto=None):
        """The planogram of one photo; upto: only its first rows, top to bottom."""
        boxes = np.array(json.load(open(det))["detections"][name], np.float32).reshape(-1, 5)[:, :4]
        img = cv2.imread(os.path.join(os.path.expanduser(data), "images", name))
        x0, y0, x1, y1 = self.sh["area"]
        area = (x0, y0, x1, y1 - 70) if self.H > self.W else (64, 64, self.W - 64, self.H - 64)
        return self.mark(RP.render(img, boxes, size=(self.W, self.H), area=area,
                                   ground="tall" if self.H > self.W else "low", mark=False, upto=upto))

    def fools(self, kind, data):
        x0, y0, x1, y1 = self.sh["area"]
        return self.mark(RF.card(kind, (self.W, self.H), (x0, y0, x1, y1 - 70), self.sh["ground"], data,
                                 title=fit(RF.GROUPS[kind][0], "ExtraBold", 72, x1 - x0), name=40))

    def numbers(self):
        c, d, (x0, y0, x1, y1) = self.card()
        items = [(claim("npu_burst"), f"to find every product, on the NPU ({claim('cf_mean')} on 8 CPU threads)", True),
                 (claim("e2e_fps"), "end to end on the board, rows, gaps and alerts included", False),
                 (claim("ap50"), "AP50 on SKU-110K's test photos, before the 8-bit export", False),
                 (f"{float(claim('gaps_real')) * 10:.0f} in 10", "reported gaps look empty, judged from the photos by two AI raters", False)]
        put(d, (x0, y0), "What I measured", "ExtraBold", 76, key="measured")
        sp = (y1 - y0 - 170) // 4
        for k, (n, line, lead) in enumerate(items):
            y = y0 + 150 + k * sp
            put(d, (x0, y), n, "ExtraBold", 84, T.ACCENT if lead else T.TEXT)
            for j, ln in enumerate(wrap(line, "SemiBold", 34, x1 - x0)):
                put(d, (x0, y + 88 + j * 42), ln, "SemiBold", 34, T.TEXT_2)
        return self.mark(c)

    def outro(self):
        c, d, (x0, y0, x1, y1) = self.card()
        y = y0 + (y1 - y0) // 2 - 260
        size = 96
        for ln in wrap("Find the empty slots", "ExtraBold", size, x1 - x0):
            put(d, (x0, y), ln, "ExtraBold", size, key="empty slots" if "empty slots" in ln else "slots" if ln == "slots" else None)
            y += 112
        for ln in wrap("YOLOX and Qualcomm IMSDK on the Dragonwing IQ-9075", "SemiBold", 40, x1 - x0):
            put(d, (x0, y + 16), ln, "SemiBold", 40, T.TEXT_2)
            y += 54
        y += 70
        put(d, (x0, y), "Free guide and code", "Bold", 40)
        parts = [REPO] if typo.width(REPO, "Bold", 38) <= x1 - x0 else [REPO.rsplit("/", 1)[0] + "/", REPO.rsplit("/", 1)[1]]
        for ln in parts:
            y += 58
            put(d, (x0, y), ln, "Bold", 38)
        credit = wrap("Shelf photos: SKU-110K (Goldman et al., CVPR 2019), shown with the authors' permission.", "SemiBold", 24, x1 - x0 - 120)
        for k, ln in enumerate(credit):
            put(d, (x0, y1 - 34 * (len(credit) - k)), ln, "SemiBold", 24, T.TEXT_2)
        return self.mark(c)
