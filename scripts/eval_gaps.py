"""Score gaps found from the detector's boxes against gaps found by the same rule from
SKU-110K's hand-labelled boxes (the reference). A reference gap counts as found when a
detected gap overlaps it with IoU >= --iou (one-to-one, greedy).

This measures what detector errors do to the gaps. It cannot say whether the rule finds what
a person would call a gap: that needs independent gap labels.

    python scripts/eval_gaps.py --det results/det/test.json --out results/gaps
"""
import argparse
import csv
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shelf import all_gaps, check_empty, find_gaps, match_gaps  # noqa: E402
from sku import load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--det", required=True)
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--split", default="test")
    ap.add_argument("--iou", type=float, default=0.3)
    ap.add_argument("--min-slots", type=float, default=0.8)
    ap.add_argument("--empty-thr", type=float, default=0.047,
                    help="also score after the emptiness check on both sides (0 = geometry only)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    a.data = os.path.expanduser(a.data)
    ann = load_split(a.data, a.split)
    det = json.load(open(a.det))["detections"]
    os.makedirs(a.out, exist_ok=True)
    tp = fp = fn = 0
    tp2 = fp2 = fn2 = 0
    rows_out = []
    for name in sorted(det):
        gt_rows, _ = find_gaps(ann[name], a.min_slots)
        d = np.array(det[name], np.float32).reshape(-1, 5)[:, :4]
        dt_rows, _ = find_gaps(d, a.min_slots)
        ref, found = all_gaps(gt_rows), all_gaps(dt_rows)
        pairs, extra, missed = match_gaps(found, ref, a.iou)
        tp += len(pairs); fp += len(extra); fn += len(missed)
        row = [name, len(ann[name]), len(d), len(ref), len(found), len(pairs), len(extra), len(missed)]
        if a.empty_thr > 0:
            img = cv2.imread(os.path.join(a.data, "images", name))
            check_empty(img, gt_rows, a.empty_thr)
            check_empty(img, dt_rows, a.empty_thr)
            ref, found = all_gaps(gt_rows), all_gaps(dt_rows)
            pairs, extra, missed = match_gaps(found, ref, a.iou)
            tp2 += len(pairs); fp2 += len(extra); fn2 += len(missed)
            row += [len(ref), len(found), len(pairs), len(extra), len(missed)]
        rows_out.append(row)
    with open(os.path.join(a.out, "per_image.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image", "gt_boxes", "det_boxes", "ref_gaps", "found_gaps", "matched", "extra", "missed"]
                   + (["ref_kept", "found_kept", "matched_kept", "extra_kept", "missed_kept"] if a.empty_thr > 0 else []))
        w.writerows(rows_out)
    rec = tp / max(1, tp + fn)
    prec = tp / max(1, tp + fp)
    summary = {"images": len(rows_out), "ref_gaps": tp + fn, "found_gaps": tp + fp, "matched": tp,
               "recall": round(rec, 4), "precision": round(prec, 4), "iou": a.iou,
               "min_slots": a.min_slots, "det": a.det, "argv": sys.argv}
    if a.empty_thr > 0:
        summary["after_emptiness_check"] = {
            "empty_thr": a.empty_thr, "ref_gaps": tp2 + fn2, "found_gaps": tp2 + fp2, "matched": tp2,
            "recall": round(tp2 / max(1, tp2 + fn2), 4), "precision": round(tp2 / max(1, tp2 + fp2), 4)}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
