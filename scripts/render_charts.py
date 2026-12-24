"""Four stills for the README, from the results files: the training curve, the first audit's verdicts, the gap
scores against the target, and an alert as the store gets it (the board's own snapshot and
message). Needs the author's brand files (scripts/look.py).

    python scripts/render_charts.py --out images
"""
import argparse
import csv
import json
import os
import sys

from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402  (puts the brand files on the path)
from look import F, T, typo  # noqa: E402
import charts as C  # noqa: E402

BIG = dict(fontsize=C.px(40), fontweight="extra bold", va="center")


def audit_first(out, path="results/gaps-audit/audit-1.csv"):
    rows = list(csv.DictReader(x for x in open(path) if not x.startswith("#")))
    kinds = [("b", "Between two products"), ("e", "At the end of a row")]
    verdicts = [("Y", "empty", F.AQUA), ("N", "not empty", F.PINK), ("?", "unclear", T.HAZE)]

    def plot(fig, ax):
        ax.set_xlim(0, 27)
        ax.set_ylim(-0.55, 1.75)
        ax.grid(False)
        ax.set_xticks([])
        ax.set_yticks([])
        for y, (k, name) in ((1, kinds[0]), (0, kinds[1])):
            left = 0
            ax.text(0, y + 0.4, name, ha="left", color=C.hexc(T.TEXT), **{**BIG, "fontsize": C.px(34)})
            for v, word, color in verdicts:
                n = sum(r["kind"] == k and r["verdict"].strip() == v for r in rows)
                if not n:
                    continue
                ax.barh(y, n - 0.08, left=left, height=0.46, color=C.hexc(color))
                ax.text(left + n / 2, y, str(n), ha="center", color=C.hexc(T.INK), **BIG)
                ax.text(left + (n if n < 3 else n / 2) * (0.5 if n < 3 else 1), y - 0.34, word, ha="center", color=C.hexc(T.TEXT), fontsize=C.px(28), va="center")
                left += n
    C.chart(out, "Row ends are rarely empty", "48 gaps from the first audit, judged from their crops",
            ["The rule on SKU-110K's hand-drawn boxes, row ends switched on"], plot, seed=LK.SEED, left=10)


def gap_scores(out, path="results/gaps-cloud-v3/summary.json", target=0.80):
    def find(d):                                     # the scores after the emptiness check
        for k, v in d.items():
            if isinstance(v, dict) and "recall" in v and ("check" in k or "empt" in k):
                return v
        raise KeyError("no scores after the check in " + path)
    s = find(json.load(open(path)))

    def plot(fig, ax):
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.6, 1.85)
        ax.grid(False)
        ax.set_yticks([])
        ax.set_xticks([])
        for y, key, line in ((1, "recall", "reference gaps the detector's boxes also gave"), (0, "precision", "reported gaps that are in the reference")):
            ax.barh(y, s[key], height=0.42, color=C.hexc(T.TEXT))
            ax.text(0, y + 0.37, f"{key.capitalize()}: {line}", ha="left", color=C.hexc(T.TEXT), **{**BIG, "fontsize": C.px(32), "fontweight": "semibold"})
            ax.text(s[key] - 0.015, y, f"{s[key]:.2f}", ha="right", color=C.hexc(T.INK), **{**BIG, "fontsize": C.px(48)})
        ax.plot([target, target], [0.72, 1.28], color=C.hexc(T.TEXT), lw=C.px(5))
        ax.text(target + 0.015, 1, f"Target {target:.2f}", ha="left", color=C.hexc(T.TEXT), **{**BIG, "fontsize": C.px(34)})
    C.chart(out, "Short of the recall I aimed for", "Gaps from the detector's boxes against gaps from the hand-drawn ones",
            ["2,935 SKU-110K test photos, after the emptiness check, IoU 0.3"], plot, seed=LK.SEED, left=10)


def training_curve(out, path="results/train/cloud/val_log.csv"):
    rows = list(csv.reader(open(path)))             # epoch from 0, AP, AP50, AP75
    x, y = [int(r[0]) + 1 for r in rows], [float(r[2]) for r in rows]

    def plot(fig, ax):
        ax.set_xlim(0, 43)
        ax.set_ylim(0.80, 0.88)
        ax.set_yticks([0.80, 0.84, 0.88])
        ax.set_xticks([10, 20, 30, 40])
        ax.plot(x, y, color=C.hexc(T.ACCENT), lw=C.px(6), marker="o", ms=C.px(16))
        for k in (0, x.index(25), len(x) - 1):
            ax.text(x[k] - (1.2 if k == 0 else 0), y[k] + (0 if k == 0 else 0.005), f"{y[k]:.3f}", ha="right" if k == 0 else "center", va="center", color=C.hexc(T.TEXT), fontsize=C.px(34), fontweight="bold")
        ax.set_xlabel("Epochs done", fontsize=C.px(30), color=C.hexc(T.TEXT_2))
    C.chart(out, "Flat after 25 epochs", "AP50 on the 588 validation photos",
            ["YOLOX-s on SKU-110K, RTX 4090, scored every five epochs"], plot, seed=LK.SEED)


def alert(out, folder="results/events-cloud", gap_id=26):
    e = next(x for x in map(json.loads, open(os.path.join(folder, "events.jsonl"))) if x["gap_id"] == gap_id)
    W, H, m = 1600, 1200, 80
    c = T.ground((W, H), "low", seed=LK.SEED)
    d = ImageDraw.Draw(c)

    def put(x, y, s, weight, size, fill=T.TEXT, key=None):
        typo.put(d, (x, y), s, weight, size, fill, anchor="lc", spans=typo.key_spans(s, key, T.ACCENT))
    put(m, 100, "An alert as it arrives", "ExtraBold", 72, key="alert")
    snap = Image.open(os.path.join(folder, e["snapshot"])).convert("RGB")
    h = 720
    w = round(snap.width * h / snap.height)
    c.paste(snap.resize((w, h), Image.LANCZOS), (m, 180))
    x = m + w + 50
    for k, (name, val) in enumerate([("Row, from 0", e["row"]), ("Slots wide", e["slots"]), ("On screen", f"{e['seen_for_s']:g} s"), ("Clip time", f"{e['t']:g} s")]):
        put(x, 225 + k * 185, str(val), "ExtraBold", 84)
        put(x, 295 + k * 185, name, "SemiBold", 34, T.TEXT_2)
    put(m, 965, "MQTT topic shelf/out_of_stock", "Bold", 40)
    put(m, 1025, f"Along the row: {e['x_span'][0]:g} to {e['x_span'][1]:g} product widths from its left end", "SemiBold", 34)
    put(m, 1105, "Snapshot and message from the board's run on the demo clip", "SemiBold", 28, T.TEXT_2)
    T.paste_mark(c, W - 64, H - 64, "r")
    c.convert("RGB").save(out, quality=90)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="images")
    a = ap.parse_args()
    for f, name in ((training_curve, "training-curve.png"), (audit_first, "audit-first.png"), (gap_scores, "gap-scores.png"), (alert, "alert.jpg")):
        f(os.path.join(a.out, name))
        print("wrote", name)
