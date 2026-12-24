"""The emptiness check, chosen on one eye audit and tested on another.

Audit 1 (results/gaps-audit/audit-1.csv) picks the edge-density threshold that best
separates empty slots (Y) from not-empty ones (N) among between-product gaps. Audit 2
(audit-2.csv, judged blind before any edge value was computed) tests it.

    python scripts/audit_edges.py --out results/gaps-audit/edge_check.json
"""
import argparse
import csv
import json
import os
import random
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shelf import all_gaps, edge_density, find_gaps  # noqa: E402
from sku import load_split  # noqa: E402


def rows(path):
    return [x for x in csv.reader(line for line in open(path) if not line.startswith("#"))][1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--out", required=True)
    ap.add_argument("--drop-lines", action="store_true", help="remove long straight lines before measuring")
    a = ap.parse_args()
    data = os.path.expanduser(a.data)
    ann = load_split(data, "test")
    img = lambda n: cv2.imread(os.path.join(data, "images", n))  # noqa: E731

    ap_lines = a.drop_lines
    a1 = [(lab[8], edge_density(img(lab[1]), [float(x) for x in lab[4:8]], drop_lines=ap_lines))
          for lab in rows("results/gaps-audit/audit-1.csv") if lab[2] == "b" and lab[8] in "YN"]
    a2 = [(lab[8], edge_density(img(lab[1]), [float(x) for x in lab[4:8]], drop_lines=ap_lines))
          for lab in rows("results/gaps-audit/audit-2.csv") if lab[8] in "YN"]

    cands = sorted({round(e, 3) for _, e in a1})
    thr = max(cands, key=lambda t: sum((e < t) == (v == "Y") for v, e in a1))

    def score(s):
        y = [e for v, e in s if v == "Y"]
        n = [e for v, e in s if v == "N"]
        ky, kn = sum(e < thr for e in y), sum(e < thr for e in n)
        return {"empty": len(y), "not_empty": len(n), "kept_empty": ky, "kept_not_empty": kn,
                "precision_before": round(len(y) / (len(y) + len(n)), 3),
                "precision_after": round(ky / max(1, ky + kn), 3),
                "empty_kept_share": round(ky / max(1, len(y)), 3),
                "edges_empty": sorted(round(e, 3) for e in y), "edges_not_empty": sorted(round(e, 3) for e in n)}

    out = {"threshold_from_audit1": thr, "audit1_tuning": score(a1), "audit2_heldout": score(a2),
           "note": "verdicts are the agent's eye judgement from crops; audit 2 was judged blind", "argv": sys.argv}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if not kk.startswith("edges")})
                      for k, v in out.items()}, indent=1))


if __name__ == "__main__":
    main()
