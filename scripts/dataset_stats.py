"""Boxes per image and disk size of the local SKU-110K copy (README claims).
Run: python scripts/dataset_stats.py --out results/dataset/stats.json"""
import argparse
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sku import load_split  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/Datasets/sku110k"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = {"argv": sys.argv, "splits": {}}
    for split in ("train", "val", "test"):
        n = np.array([len(b) for b in load_split(a.data, split).values()])
        out["splits"][split] = {"images": int(len(n)), "boxes": int(n.sum()), "min": int(n.min()),
                                "p5": int(np.percentile(n, 5)), "median": int(np.median(n)),
                                "p95": int(np.percentile(n, 95)), "max": int(n.max()), "mean": round(float(n.mean()), 1)}
    du = subprocess.run(["du", "-sk", a.data], capture_output=True, text=True).stdout.split()[0]
    out["disk_gb"] = round(int(du) / 1024 / 1024, 1)
    out["disk_note"] = "du -sk of the whole local copy (images, annotations, any extras)"
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
