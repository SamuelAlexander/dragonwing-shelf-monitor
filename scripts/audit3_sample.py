"""Audit 3: a blind eye check of what the trained detector reports. Samples 48 gaps the
system keeps (after the emptiness check) and 24 it rejects, from 400 random test images that
audits 1 and 2 did not use (seed 13), shuffles them together and draws numbered crops with
no sign of which is which. The kept/rejected key goes to a separate file, read only after
every crop has a verdict.

    python scripts/audit3_sample.py --det results/det/test_cloud_float.json --sheets /tmp/audit3
"""
import argparse, csv, json, os, random, sys
import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shelf import all_gaps, check_empty, find_gaps  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--det", required=True)
ap.add_argument("--data", default="~/Datasets/sku110k")
ap.add_argument("--sheets", required=True)
ap.add_argument("--thr", type=float, default=0.047)
a = ap.parse_args()
data = os.path.expanduser(a.data)
det = json.load(open(a.det))["detections"]
used = {r[1] for f in ("results/gaps-audit/audit-1.csv", "results/gaps-audit/audit-2.csv")
        for r in csv.reader(l for l in open(f) if not l.startswith("#")) if r[0] != "idx"}
rng = random.Random(13)
names = rng.sample(sorted(n for n in det if n not in used), 400)
kept, rej = [], []
for n in names:
    img = cv2.imread(os.path.join(data, "images", n))
    rows, _ = find_gaps(np.array(det[n], np.float32).reshape(-1, 5)[:, :4])
    dropped = check_empty(img, rows, a.thr)
    kept += [(n, g) for g in all_gaps(rows) if g.kind == "between"]
    rej += [(n, g) for g in dropped if g.kind == "between"]
items = [(n, g, "kept") for n, g in rng.sample(kept, 48)] + [(n, g, "rejected") for n, g in rng.sample(rej, 24)]
rng.shuffle(items)
os.makedirs(a.sheets, exist_ok=True)
with open("results/gaps-audit/audit-3.csv", "w", newline="") as f:
    f.write("# Blind eye audit of the trained detector's gaps (results/det/test_cloud_float.json), 400 random test\n"
            "# images not in audits 1-2, seed 13: 48 kept by the emptiness check + 24 rejected, shuffled. Judged by eye\n"
            "# by the agent from numbered crops on 2026-12-10 with the key hidden. Y = empty slot, N = product or no slot, ? = cannot tell.\n")
    w = csv.writer(f); w.writerow(["idx", "image", "slots", "x1", "y1", "x2", "y2", "verdict"])
    for i, (n, g, _) in enumerate(items):
        w.writerow([i, n, round(g.slots, 2)] + [round(float(v), 1) for v in g.box] + [""])
json.dump({str(i): k for i, (_, _, k) in enumerate(items)}, open("results/gaps-audit/audit-3-key.json", "w"))
tiles = []
for i, (n, g, _) in enumerate(items):
    img = cv2.imread(os.path.join(data, "images", n))
    x1, y1, x2, y2 = g.box
    w_, h_ = x2 - x1, y2 - y1
    s = max(w_ * 3, h_ * 2.2)
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    X1, Y1 = int(max(0, cx - s / 2)), int(max(0, cy - s / 2))
    X2, Y2 = int(min(img.shape[1], cx + s / 2)), int(min(img.shape[0], cy + s / 2))
    c = img[Y1:Y2, X1:X2].copy()
    k = 300 / max(c.shape[:2])
    c = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    cv2.rectangle(c, (int((x1 - X1) * k), int((y1 - Y1) * k)), (int((x2 - X1) * k), int((y2 - Y1) * k)), (255, 255, 0), 1)
    t = np.full((320, 300, 3), 30, np.uint8)
    t[20:20 + c.shape[0], :c.shape[1]] = c
    cv2.putText(t, str(i), (4, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    tiles.append(t)
for s in range(0, len(tiles), 12):
    grid = tiles[s:s + 12] + [np.full((320, 300, 3), 30, np.uint8)] * (12 - len(tiles[s:s + 12]))
    sheet = np.vstack([np.hstack(grid[r * 4:(r + 1) * 4]) for r in range(3)])
    cv2.imwrite(os.path.join(a.sheets, f"sheet{s // 12}.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
print(len(kept), "kept candidates,", len(rej), "rejected candidates; wrote", len(items), "crops")
