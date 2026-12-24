"""The gap rule on three labelled test shelves gives the counts shown in
images/rule-on-labels.jpg. Needs the 1280-px SKU-110K copy (skipped without it).
Run: python tests/test_shelf.py"""
import os
import sys

import cv2

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from shelf import all_gaps, check_empty, find_gaps  # noqa: E402
from sku import load_split  # noqa: E402

DATA = os.path.expanduser(os.environ.get("SKU110K", "~/Datasets/sku110k"))
# test_760: 9 rows since the long-link limits (2026-12-11): the top layer of stacked bags on
# the top shelf is now a row of its own (only 2 of its 5 boxes rest on a row below, short
# of the half that folding needs); its kept gaps are unchanged. 4 rejected since the merge
# uses the shorter chain's height: three boxes at the right end of one shelf stand at another
# level and no longer join it (2026-12-11).
WANT = {"test_1103.jpg": (189, 8, 3, 2), "test_1189.jpg": (173, 10, 10, 0), "test_760.jpg": (145, 9, 2, 4)}


def test_rule_on_labels():
    gt = load_split(DATA, "test")
    for name, want in WANT.items():
        b = gt[name]
        rows, _ = find_gaps(b)
        rej = check_empty(cv2.imread(os.path.join(DATA, "images", name)), rows, 0.047)
        got = (len(b), len(rows), len(all_gaps(rows)), len(rej))
        assert got == want, (name, got, want)


if __name__ == "__main__":
    if not os.path.isfile(os.path.join(DATA, "annotations", "annotations_test.csv")):
        print("skip test_rule_on_labels: no labeled dataset at", DATA)
    else:
        test_rule_on_labels()
        print("ok test_rule_on_labels")
