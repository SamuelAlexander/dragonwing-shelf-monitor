# The detector's gaps against the gaps from SKU-110K's own boxes

    python scripts/eval_gaps.py --det results/det/test_cloud_float.json --out results/gaps-cloud-v3

The same rule runs on the hand-drawn boxes (the reference) and on the trained detector's boxes, 2,935
test photos, matched one to one at IoU 0.3. The project's target was a recall of 0.80: missed.

| | Reference / found / matched | Recall | Precision |
|---|---|---|---|
| Every candidate space | 13,854 / 12,524 / 7,738 | 0.559 | 0.618 |
| After the emptiness check | 6,475 / 6,339 / 4,181 | 0.646 | 0.660 |

`per_image.csv` has every photo. `../gaps-cloud/conf-sweep/` holds an earlier version of the row rule at
detector confidences 0.2 to 0.5, where recall stayed between 0.52 and 0.55, and with looser matching.
