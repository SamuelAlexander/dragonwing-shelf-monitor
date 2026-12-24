"""The guide's short clips and the launch video, from the same scenes, in four shapes: 4:3 (the
README's GIFs), 4:5 (feeds), 9:16 (Shorts and Reels, inside the safe zone) and 16:9 (YouTube).
Captions only; the MP4s carry a silent audio track. The scenes are in scripts/film.py and here.

  live       gaps on the board's run: amber while the 2 s hold runs, red once the alert is out
  steps      the rule's four steps on one shelf
  training   the detector's boxes after one short epoch and after the full training
  rows       shelf rows found one by one, then the spaces, then the ones kept
  views      a view that works and three that don't
  eightbit   the float model's boxes, then the 8-bit model's on the NPU
  hold       a gap that stays and one that flickers: only the first raises an alert
  plan       the planogram, built row by row
  edges      what the emptiness check measures, right and wrong
  stores     three more shelves from the board's run
  misses     reported but not empty; empty but not reported
  race       the same model on the NPU and on the CPU, drawn from the measured means
  launch     the launch video, about a minute, from the clips above

    python scripts/clips.py hold --shape 4x3 --out images/hold.gif [--width 720 --gif-fps 10]
    python scripts/clips.py launch --shape 16x9 --out media/shelf-monitor-16x9.mp4
    python scripts/clips.py all --shape 9x16 --stills OUT_DIR      # one frame per shot, as PNGs
Video goes to $FFMPEG (default ffmpeg).
"""
import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageEnhance

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402
import render_failures as RF  # noqa: E402
from compare_npu import match  # noqa: E402
from film import FPS, ROOT, SEG, SHAPES, Film, Run, claim, fit, put, wrap  # noqa: E402
from look import F, T, typo  # noqa: E402
from shelf import all_gaps, check_empty, edge_density, find_gaps, iou  # noqa: E402
from sku import load_split  # noqa: E402

LAB, MAC, NPU = ("SKU-110K photo, its hand-drawn boxes", "SKU-110K test photo, run on the computer",
                 "SKU-110K test photos, run on the board")
STAYS, FLICKERS, HOLD_PHOTO = (772, 702, 1029, 866), (342, 353, 421, 515), 3   # two spaces on the clip's fourth photo
CROPS = [(31, "Empty shelf"), (22, "Tubes the labels skipped"),
         (39, "Empty, but the dividers show"), (9, "Plain green packs")]
STORES = [(0, "Stomach medicine"), (1, "Skin care"), (5, "Deodorant")]      # places in the clip
VIEWS = [("test_1131.jpg", "Square-on", "rows follow the shelves"), ("test_793.jpg", "Down the aisle", "rows break up"),
         ("test_2323.jpg", "Fridge doors", "door frames look empty"), ("test_75.jpg", "Peg-hook wall", "no shelf line to follow")]


class Clips(Film):
    def __init__(self, shape, run, a):
        super().__init__(shape, run)
        self.clip, self.a, self.data, self.memo = a.clip, a, os.path.expanduser(a.data), {}

    def keep(self, key, make):
        if key not in self.memo:
            self.memo[key] = make()
        return self.memo[key]

    # ---- a photo with a caption: on the photo in 4:3, beside or under it in the other shapes
    def scene(self, img, draw, head, big, says, source, key=None, dim=1.0, state=None, corner="br"):
        x, y, w, h = self.sh["foot"]
        k = w / img.width
        v = img.resize((w, h), Image.LANCZOS)
        if dim < 1:
            v = ImageEnhance.Brightness(v).enhance(dim)
        o = self.overlay(v)
        draw(o, k)
        if not self.sh["side"]:
            LK.label(o, [(head, "ExtraBold", T.TEXT)], 44)
            LK.label(o, ([(big, "ExtraBold", state or T.TEXT)] if big else []) + [(says, "SemiBold", T.TEXT)], 36, y=F.EDGE * o.s + 68 * o.s)
        c = self.base()
        self.place(c, o.render(), corner)
        if self.sh["side"]:
            x0, y0, x1, y1 = self.sh["side"]
            d, wide = ImageDraw.Draw(c), x1 - x0
            yy = y0 + 4
            for ln in wrap(head, "ExtraBold", 50, wide):
                put(d, (x0, yy), ln, "ExtraBold", 50, key=key)
                yy += 62
            yy += 24
            if big:
                size = fit(big, "ExtraBold", 110, wide)
                put(d, (x0, yy + size * 0.35), big, "ExtraBold", size, T.TEXT)
                yy += round(size * 1.05) + 16
            for ln in wrap(says, "SemiBold", 38, wide):
                put(d, (x0, yy + 8), ln, "SemiBold", 38)
                yy += 50
            inset = 90 if self.shape == "9x16" else 0
            lines = wrap(source, "SemiBold", 20, wide - 90)
            for n, ln in enumerate(lines):
                put(d, (x0 + inset, y1 - 26 * (len(lines) - n) + 8), ln, "SemiBold", 20, T.TEXT_2)
        return c

    # ---- data
    def photo(self, name):
        """A dataset photo cut to 4:3 around its middle, and where the cut starts."""
        def cut():
            img = cv2.imread(os.path.join(self.data, "images", name))
            H, W = img.shape[:2]
            h, w = min(H, W * 3 // 4), min(W, H * 4 // 3)
            x, y = (W - w) // 2, (H - h) // 2
            return img, LK.pil(img[y:y + h, x:x + w]), np.array([x, y, x, y], np.float32)
        return self.keep(("photo", name), cut)

    def dets(self, path, name):
        d = self.keep(("det", path), lambda: json.load(open(os.path.join(ROOT, path)))["detections"])
        return np.array(d[name], np.float32).reshape(-1, 5)[:, :4]

    def rule(self, name, boxes):
        def run():
            img, _, off = self.photo(name)
            rows, tilt = find_gaps(boxes)
            rej = check_empty(img, rows, 0.047)
            return rows, tilt, [g.box - off for g in all_gaps(rows)], [g.box - off for g in rej]
        return self.keep(("rule", name, len(boxes)), run)

    # ---- the clips: each returns [(seconds, a function that draws frame n)]
    def still(self, secs, make):
        key = object()
        return secs, lambda n: self.keep(key, make)

    def c_live(self, photos=(2, 3)):
        order = [(p * SEG + n, k + 1) for k, p in enumerate(photos) for n in range(SEG)]
        return [(len(order) / FPS, lambda n: self.live(*order[n]))]

    def c_steps(self, secs=2.0):
        return [self.still(secs, lambda s=s: self.step(420, s)) for s in range(4)]

    def c_training(self):
        out = []
        for name in ("test_1241.jpg",):
            _, img, off = self.photo(name)
            for path, says in (("results/det/test300_ep0_float.json", "found after 1 epoch on 400 photos"),
                               ("results/det/test_cloud_float.json", "found after 40 epochs on 8,215 photos")):
                b = self.dets(path, name) - off
                mid = (b[:, 1] + b[:, 3]) / 2
                b = b[(mid > 0) & (mid < img.height)]             # what the crop shows
                out.append(self.still(2.2, lambda b=b, says=says, img=img: self.scene(
                    img, lambda o, k: LK.products(o, b * k), "What training buys", str(len(b)), says, MAC, key="training")))
        return out

    def c_rows(self, name="test_1131.jpg"):
        gt = self.keep("gt", lambda: load_split(self.data, "test"))[name]
        rows, tilt, kept, rej = self.rule(name, gt)
        _, img, off = self.photo(name)
        b = gt - off
        idx = [r.idx for r in rows if ((b[r.idx, 1] + b[r.idx, 3]) / 2 > 0).any() and (b[r.idx, 1] < img.height).any()]   # the crop's rows
        out = [self.still(0.9, lambda: self.scene(img, lambda o, k: LK.products(o, b * k, thin=True), "Shelf rows",
                                                  str(len(b)), "labeled products", LAB, key="rows", dim=0.75))]
        for m in range(1, len(idx) + 1):
            out.append(self.still(0.4 if m < len(idx) else 1.0, lambda m=m: self.scene(
                img, lambda o, k: LK.rows(o, b * k, idx[:m], tilt), "Shelf rows", str(m), "row" if m == 1 else "rows", LAB, key="rows", dim=0.75)))
        n = len(kept) + len(rej)
        out.append(self.still(1.3, lambda: self.scene(img, lambda o, k: LK.candidates(o, LK.scale_boxes(kept + rej, k)),
                                                      "Shelf rows", str(n), "spaces a product wide", LAB, key="rows", dim=0.75)))
        out.append(self.still(2.0, lambda: self.scene(img, lambda o, k: LK.verdicts(o, LK.scale_boxes(kept, k), LK.scale_boxes(rej, k), zoned=True),
                                                      "Shelf rows", str(len(kept)), "look empty, so they are kept", LAB, key="rows")))
        return out

    def c_views(self):
        out = []
        for name, head, says in VIEWS:
            b = self.dets("results/det/test_cloud_float.json", name)
            rows, tilt, kept, rej = self.rule(name, b)
            _, img, off = self.photo(name)

            def draw(o, k, b=b, off=off, rows=rows, tilt=tilt, kept=kept):
                LK.rows(o, (b - off) * k, [r.idx for r in rows], tilt, thin=True)
                LK.verdicts(o, LK.scale_boxes(kept, k), [])
            out.append(self.still(1.9, lambda img=img, draw=draw, head=head, says=says: self.scene(
                img, draw, head, "", says, MAC, corner="bl" if head == "Fridge doors" else "br")))      # the mark is lost over the bottles
        return out

    def c_eightbit(self):
        read = lambda p: [json.loads(x) for x in open(os.path.join(ROOT, p))]  # noqa: E731
        cpu, npu = read("results/npu/test20_cloud_mac_cpu_float.jsonl"), read("results/npu/test20_cloud_npu.jsonl")
        out, clip = [], os.path.join(os.path.dirname(self.clip), "test20.mp4")
        for i in (14,):
            cap = cv2.VideoCapture(clip)
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            img = LK.pil(cap.read()[1])
            c, n = (np.array(r[i]["boxes"], np.float32).reshape(-1, 5) for r in (cpu, npu))
            same = [j for _, j, _ in match(c, n, 0.5)]
            extra = [j for j in range(len(n)) if j not in same]

            def draw(o, k, n=n, same=same, extra=extra):
                LK.products(o, n[same, :4] * k)
                LK.products(o, n[extra, :4] * k, F.PINK)
            out.append(self.still(2.0, lambda img=img, c=c: self.scene(img, lambda o, k: LK.products(o, c[:, :4] * k), "Float model",
                                                                       str(len(c)), "boxes on the computer", NPU)))
            out.append(self.still(2.8, lambda img=img, draw=draw, c=c, same=same, extra=extra: self.scene(
                img, draw, "8-bit on the NPU", f"{len(same)} of {len(c)}", f"found again, {len(extra)} extra in pink", NPU, key="NPU")))
        return out

    def two(self, title, key, tiles, foot=390):
        """A brand card with two tiles side by side: returns the canvas, its draw and the tiles' boxes."""
        c, d, (x0, y0, x1, y1) = self.card()
        put(d, (x0, y0 + 30), title, "ExtraBold", fit(title, "ExtraBold", 72, x1 - x0), key=key)
        g = 32
        w = (x1 - x0 - g) // 2
        h = min(round(w * 1.25), y1 - y0 - foot)
        top = y0 + 110
        boxes = []
        for n, t in enumerate(tiles):
            x = x0 + n * (w + g)
            c.paste(t(w, h), (x, top))
            boxes.append((x, top, w, h))
        return c, d, boxes

    def c_hold(self):
        """Real time: four seconds of the clip, then two on the outcome."""
        r, f0 = self.run, HOLD_PHOTO * SEG
        seen = [[any(iou(b, g[:4]) > 0.3 for g in r.recs[f0 + n]["gaps"]) for n in range(SEG)] for b in (STAYS, FLICKERS)]
        alert = next(a for a in r.alerts if a["frame"] // SEG == HOLD_PHOTO and iou(a["box"], STAYS) > 0.3)
        assert not any(a["frame"] // SEG == HOLD_PHOTO and iou(a["box"], FLICKERS) > 0.3 for a in r.alerts)
        fired = alert["frame"] - f0

        def draw(n):
            n = min(n, SEG - 1)
            frame = r.frame(f0 + n)

            def tile(box, k):
                def make(w, h):
                    s = max((box[2] - box[0]) * 1.35 / w, (box[3] - box[1]) * 1.6 / h)
                    X = min(max(0, (box[0] + box[2]) / 2 - w * s / 2), frame.width - w * s)
                    Y = min(max(0, (box[1] + box[3]) / 2 - h * s / 2), frame.height - h * s)
                    v = frame.crop((round(X), round(Y), round(X + w * s), round(Y + h * s))).resize((w, h), Image.LANCZOS)
                    now = [g[:4] for g in r.recs[f0 + n]["gaps"] if iou(box, g[:4]) > 0.3]
                    o = F.Overlay(v, s=0.9)
                    b = np.array(r.recs[f0 + n]["boxes"], np.float32).reshape(-1, 5)[:, :4]
                    LK.products(o, (b - np.array([X, Y, X, Y], np.float32)) / s, thin=True)
                    for g in now[:1]:
                        o.box(LK.xywh([(g[0] - X) / s, (g[1] - Y) / s, (g[2] - X) / s, (g[3] - Y) / s]), F.ALERT if k == 0 and n >= fired else F.WARN)
                    return o.render()
                return make
            c, d, boxes = self.two("Only a gap that stays", "stays", [tile(STAYS, 0), tile(FLICKERS, 1)])
            for k, (x, y, w, h) in enumerate(boxes):
                yb = y + h + 34
                px = w / SEG
                d.rectangle((x, yb, x + w, yb + 34), fill=T.TEAL)
                for m in range(n + 1):                           # one mark per frame the gap was seen in
                    if seen[k][m]:
                        d.rectangle((x + m * px, yb, x + (m + 1) * px, yb + 34), fill=T.ALERT if k == 0 and m >= fired else T.WARN)
                d.line((x + fired * px, yb - 10, x + fired * px, yb + 44), fill=T.TEXT, width=3)
                put(d, (x + fired * px, yb + 68), "2 s", "Bold", 30, anchor="mc")
                hits = sum(seen[k][:n + 1])
                if k == 0 and n >= fired:
                    d.rectangle((x, yb + 104, x + w, yb + 204), fill=T.ALERT_FILL, outline=T.ALERT, width=2)
                    put(d, (x + 24, yb + 136), "Out of stock", "ExtraBold", fit("Out of stock", "ExtraBold", 40, w - 48))
                    put(d, (x + 24, yb + 178), f"row {alert['row'] + 1}, {alert['slots']:.1f} slots, sent", "SemiBold", 26)
                else:
                    word = "Checking" if k == 0 else ("No alert" if n >= SEG - 1 else "Flickers")
                    put(d, (x, yb + 136), word, "ExtraBold", 40, T.WARN if n < SEG - 1 else T.TEXT)
                    put(d, (x, yb + 178), f"seen in {hits} of {n + 1} frames", "SemiBold", 28, T.TEXT_2)
            return self.mark(c)
        return [(6.0, draw)]

    def c_plan(self):
        n = 8
        make = lambda m: self.plan(self.data, self.a.det, upto=m)  # noqa: E731
        return [self.still(0.4, lambda m=m: make(m)) for m in range(1, n)] + [self.still(2.6, lambda: make(None))]

    def c_edges(self):
        rows = {r[0]: r for r in csv.reader(x for x in open(os.path.join(ROOT, "results/gaps-audit/audit-2.csv")) if not x.startswith("#"))}
        return [self.still(1.8, lambda i=i, name=name: self.edge_card(rows[str(i)], name)) for i, name in CROPS]

    def edge_card(self, r, name, thr=0.047, top_of_scale=0.2):
        img = cv2.imread(os.path.join(self.data, "images", r[1]))
        x1, y1, x2, y2 = box = [float(v) for v in r[4:8]]
        e = edge_density(img, box)
        kept, empty = e < thr, r[8] == "Y"

        def look(edges):
            def make(w, h):
                s = max((x2 - x1) * 1.5 / w, (y2 - y1) * 1.5 / h)
                s = min(s, img.shape[1] / w, img.shape[0] / h)
                X = min(max(0, (x1 + x2 - w * s) / 2), img.shape[1] - w * s)
                Y = min(max(0, (y1 + y2 - h * s) / 2), img.shape[0] - h * s)
                b = [(x1 - X) / s, (y1 - Y) / s, (x2 - X) / s, (y2 - Y) / s]
                v = LK.pil(img[round(Y):round(Y + h * s), round(X):round(X + w * s)]).resize((w, h), Image.LANCZOS)
                if edges:                                        # the edge pixels the check counts, in its own crop
                    mx, my = (x2 - x1) * 0.1, (y2 - y1) * 0.1
                    p = cv2.cvtColor(img[int(y1 + my):int(y2 - my), int(x1 + mx):int(x2 - mx)], cv2.COLOR_BGR2GRAY)
                    p = cv2.Canny(cv2.resize(p, (max(8, round(p.shape[1] * 96 / p.shape[0])), 96), interpolation=cv2.INTER_AREA), 60, 150)
                    v = ImageEnhance.Brightness(v).enhance(0.25)
                    ew, eh = round((b[2] - b[0]) * 0.8), round((b[3] - b[1]) * 0.8)
                    m = Image.fromarray(p).resize((ew, eh), Image.NEAREST)
                    v.paste(Image.new("RGB", (ew, eh), T.TEXT), (round(b[0] + (b[2] - b[0]) * 0.1), round(b[1] + (b[3] - b[1]) * 0.1)), m)
                o = F.Overlay(v, s=0.9)
                o.box(LK.xywh(b), F.ALERT if kept else F.SEEN)
                return o.render()
            return make
        c, d, boxes = self.two("Is it plain or busy?", "plain or busy?", [look(False), look(True)], foot=430)
        x0, (x, y, w, h) = boxes[0][0], boxes[1]
        x1_, yb = x + w, y + h + 40
        px = (x1_ - x0) / top_of_scale
        put(d, (x0, yb + 14), name, "ExtraBold", fit(name, "ExtraBold", 46, x1_ - x0))
        yb += 74
        d.rectangle((x0, yb, x1_, yb + 30), fill=T.TEAL)
        d.rectangle((x0, yb, x0 + min(e, top_of_scale) * px, yb + 30), fill=T.TEXT)
        d.line((x0 + thr * px, yb - 12, x0 + thr * px, yb + 42), fill=T.ACCENT, width=6)
        put(d, (x0 + thr * px, yb + 64), f"limit {thr}", "Bold", 28, T.TEXT, anchor="mc")
        right = kept == empty
        word = ("Kept as empty" if kept else "Rejected") + (", rightly" if right else ", wrongly")
        put(d, (x0, yb + 122), f"{e:.3f} edges", "Bold", fit(f"{e:.3f} edges", "Bold", 40, (x1_ - x0) // 2 - 20))
        put(d, (x1_, yb + 122), word, "Bold", fit(word, "Bold", 40, (x1_ - x0) // 2), anchor="rc")
        return self.mark(c)

    def c_stores(self):
        out = []
        for p, head in STORES:
            f = p * SEG + 90
            rec = self.run.recs[f]
            b, kept = np.array(rec["boxes"], np.float32).reshape(-1, 5)[:, :4], []
            for g in rec["gaps"]:                                # a space two rows report counts once, as in alerts.py
                if all(iou(g[:4], h[:4]) < 0.3 for h in kept):
                    kept.append(g)
            for secs, on in ((1.0, False), (1.9, True)):
                def draw(o, k, on=on, b=b, kept=kept):
                    LK.products(o, b * k, thin=True)
                    if on:
                        LK.verdicts(o, LK.scale_boxes(kept, k), [])
                big, says = (str(len(kept)), "gaps that look empty") if on else (str(len(b)), "products found")
                out.append(self.still(secs, lambda f=f, draw=draw, head=head, big=big, says=says: self.scene(
                    self.run.frame(f), draw, head, big, says, NPU)))
        return out

    def c_misses(self, secs=3.0):
        return [self.still(secs, lambda k=k: self.fools(k, self.data)) for k in ("false", "missed")]

    def c_race(self):
        """Counts of photos done after t seconds of back-to-back inference, from the means in claims.tsv."""
        ms = [("NPU, 8-bit", float(claim("npu_burst").split()[0]), True), ("CPU, 8-bit, 8 threads", float(claim("cw_mean").split()[0]), False),
              ("CPU, float, 8 threads", float(claim("cf_mean").split()[0]), False)]
        run = 3.0

        def draw(n):
            t = min((n + 1) / FPS, run)
            c, d, (x0, y0, x1, y1) = self.card()
            head = ["NPU against CPU"]
            for j, ln in enumerate(head):
                put(d, (x0, y0 + 30 + j * 84), ln, "ExtraBold", 72, key="NPU")
            top = y0 + 30 + 84 * len(head)
            sp = min((y1 - top - 110) // 3, 300)
            for k, (name, m, lead) in enumerate(ms):
                y, done = top + 20 + k * sp, int(t * 1000 / m)
                put(d, (x0, y + 16), name, "Bold", fit(name, "Bold", 38, (x1 - x0) * 0.55))
                put(d, (x1, y + 16), f"{m:g} ms each", "SemiBold", 34, T.TEXT_2, anchor="rc")
                full = (x1 - x0 - 190) * ms[0][1] / m
                d.rectangle((x0, y + 56, x0 + max(4, full * t / run), y + 56 + 84), fill=T.ACCENT if lead else T.HAZE)
                put(d, (x0 + max(4, full * t / run) + 20, y + 98), str(done), "ExtraBold", 64, T.ACCENT if lead else T.TEXT)
            put(d, (x0, y1 - 62), f"Shelf photos after {t:.1f} s", "Bold", 36)
            s = "Inference only, drawn from the measured means"
            put(d, (x0, y1 - 18), s, "SemiBold", fit(s, "SemiBold", 28, x1 - x0 - 110), T.TEXT_2)
            return self.mark(c)
        return [(4.6, draw)]

    def c_launch(self):
        return (self.c_live((2, 3, 1, 4)) + self.c_steps(1.9) + self.c_hold() + self.c_plan() + self.c_edges()[:2]
                + self.c_misses(3.0) + self.c_race() + [self.still(6.0, self.numbers), self.still(5.0, self.outro)])


NAMES = ["live", "steps", "training", "rows", "views", "eightbit", "hold", "plan", "edges", "stores", "misses", "race"]
# colors the GIF palette must hold whatever else is in the frames (brand v4 states and boxes)
RESERVED = [F.AZURE, F.PINK, F.AQUA, F.LIME, F.WARN, F.ALERT, T.ALERT_FILL, T.OK, T.ACCENT, T.INK, T.TEXT, T.HAZE]


def rgb(c):
    return tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) if isinstance(c, str) else tuple(c[:3])


def frames(seq, fps=FPS, fade=0):
    prev = None                                   # each shot after the first dissolves in over 0.2 s
    for secs, draw in seq:
        for q in range(round(secs * fps)):
            n = min(int(q * FPS / fps), int(secs * FPS) - 1)
            f = np.asarray(draw(n).convert("RGB"))
            if prev is not None and q < fade:
                f = (prev * (1 - (q + 1) / (fade + 1)) + f * ((q + 1) / (fade + 1))).astype(np.uint8)
            yield f
        prev = f.astype(np.float32)


def mp4(seq, out, size):
    enc = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "%dx%d" % size,
                            "-r", str(FPS), "-i", "-", "-f", "lavfi", "-i", "anullsrc=channel_layout=stereo:sample_rate=48000", "-shortest",
                            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-profile:v", "high", "-pix_fmt", "yuv420p",
                            "-threads", "4", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    for f in frames(seq, fade=6):
        enc.stdin.write(f.tobytes())
    enc.stdin.close()
    if enc.wait():
        sys.exit("ffmpeg failed")


def gif(seq, out, width, fps, colours):
    """One palette for the whole clip: the most used colors plus RESERVED, no dither, so a still
    shot costs nothing after its first frame."""
    small, h = [], None
    for f in frames(seq, fps):
        im = Image.fromarray(f)
        h = h or round(im.height * width / im.width / 2) * 2
        small.append(np.asarray(im.resize((width, h), Image.LANCZOS)))
    keep = [rgb(c) for c in RESERVED]
    pick = small[:: max(1, len(small) // 24)]
    sheet = Image.fromarray(np.vstack([p[::2, ::2] for p in pick])).quantize(colours - len(keep), Image.Quantize.MEDIANCUT)
    cols = np.array(sheet.getpalette()[: 3 * (colours - len(keep))]).reshape(-1, 3).tolist() + keep
    with tempfile.TemporaryDirectory() as tmp:
        pal = os.path.join(tmp, "pal.png")
        Image.fromarray(np.array((cols + [cols[0]] * 256)[:256], np.uint8).reshape(16, 16, 3)).save(pal)
        enc = subprocess.Popen([os.environ.get("FFMPEG", "ffmpeg"), "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{h}",
                                "-r", str(fps), "-i", "-", "-i", pal, "-lavfi", "[0:v][1:v]paletteuse=dither=none:diff_mode=rectangle",
                                "-loop", "0", out], stdin=subprocess.PIPE)
        for s in small:
            enc.stdin.write(s.tobytes())
        enc.stdin.close()
        if enc.wait():
            sys.exit("ffmpeg failed")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip_name", choices=NAMES + ["launch", "all"])
    ap.add_argument("--shape", choices=list(SHAPES), required=True)
    ap.add_argument("--clip", default=os.path.expanduser("~/Datasets/sku110k/clips/shelves6.mp4"))
    ap.add_argument("--frames", default=os.path.join(ROOT, "results/npu/shelves6_cloud_npu.jsonl"))
    ap.add_argument("--events", default=os.path.join(ROOT, "results/events-cloud/events.jsonl"))
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--det", default=os.path.join(ROOT, "results/det/test_1103.json"))
    ap.add_argument("--out", help=".mp4 or .gif; with all, a folder that gets one MP4 per clip")
    ap.add_argument("--width", type=int, default=720, help="GIF width")
    ap.add_argument("--gif-fps", type=int, default=10)
    ap.add_argument("--colors", type=int, default=256)
    ap.add_argument("--stills", help="write the middle frame of every shot as a PNG to this folder")
    a = ap.parse_args()
    film = Clips(a.shape, Run(a.frames, a.events, a.clip), a)
    for name in NAMES if a.clip_name == "all" else [a.clip_name]:
        seq = getattr(film, "c_" + name)()
        secs = round(sum(s for s, _ in seq), 1)
        if a.stills:
            os.makedirs(a.stills, exist_ok=True)
            for k, (s, draw) in enumerate(seq):
                at = range(40, int(s * FPS), 60) if name in ("live", "hold") else [int(s * FPS) - 1]
                for n in at:
                    draw(n).save(os.path.join(a.stills, f"{name}-{a.shape}-{k:02d}-{n:03d}.png"))
            print(name, a.shape, secs, "s, stills")
            continue
        out = os.path.join(a.out, f"{name}-{a.shape}.mp4") if a.clip_name == "all" else a.out
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        if out.endswith(".gif"):
            gif(seq, out, a.width, a.gif_fps, a.colors)
        else:
            mp4(seq, out, (film.W, film.H))
        print(f"wrote {out}, {secs} s, {os.path.getsize(out) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
