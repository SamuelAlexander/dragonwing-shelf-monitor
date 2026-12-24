"""Do the NPU's boxes match a float CPU run? Compare two JSON-lines files from the same
clip, frame by frame: shelf_frames.py on the board (w8a8 on the NPU, inside IMSDK) and
clip_frames.py with the float TFLite on a CPU. A CPU box counts as matched when an NPU box
overlaps it with IoU >= --iou (one to one, greedy by IoU).

    python scripts/compare_npu.py results/npu/test20_cloud_mac_cpu_float.jsonl results/npu/test20_cloud_npu.jsonl \
        --out results/npu/cloud_diff.json
"""
import argparse
import json
import sys

import numpy as np


def iou_matrix(a, b):
    ix = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inter = ix * iy
    area = lambda x: (x[:, 2] - x[:, 0]) * (x[:, 3] - x[:, 1])  # noqa: E731
    return inter / (area(a)[:, None] + area(b)[None, :] - inter + 1e-9)


def match(a, b, thr):
    if len(a) == 0 or len(b) == 0:
        return []
    m = iou_matrix(a[:, :4], b[:, :4])
    pairs, ua, ub = [], set(), set()
    for k in np.argsort(-m, axis=None):
        i, j = divmod(int(k), m.shape[1])
        if m[i, j] < thr:
            break
        if i in ua or j in ub:
            continue
        ua.add(i); ub.add(j)
        pairs.append((i, j, float(m[i, j])))
    return pairs


def load(path):
    out = {}
    for line in open(path):
        r = json.loads(line)
        out[r["frame"]] = (np.array(r["boxes"], np.float32).reshape(-1, 5), len(r["gaps"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cpu")
    ap.add_argument("npu")
    ap.add_argument("--iou", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    cpu, npu = load(a.cpu), load(a.npu)
    frames = sorted(set(cpu) & set(npu))
    per, n_cpu, n_npu, n_match, ious, dscore = [], 0, 0, 0, [], []
    for f in frames:
        (c, cg), (n, ng) = cpu[f], npu[f]
        p = match(c, n, a.iou)
        n_cpu += len(c); n_npu += len(n); n_match += len(p)
        ious += [x[2] for x in p]
        dscore += [abs(float(c[i, 4] - n[j, 4])) for i, j, _ in p]
        per.append({"frame": f, "cpu_boxes": len(c), "npu_boxes": len(n), "matched": len(p),
                    "cpu_gaps": cg, "npu_gaps": ng})
    res = {"frames": len(frames), "frames_only_in_cpu": len(set(cpu) - set(npu)),
           "frames_only_in_npu": len(set(npu) - set(cpu)), "iou": a.iou,
           "cpu_boxes": n_cpu, "npu_boxes": n_npu, "matched": n_match,
           "match_rate": round(n_match / max(1, n_cpu), 4),
           "npu_matched_share": round(n_match / max(1, n_npu), 4),
           "max_boxes_in_a_frame_npu": max((x["npu_boxes"] for x in per), default=0),
           "mean_iou_of_matches": round(float(np.mean(ious)), 4) if ious else None,
           "mean_abs_score_diff": round(float(np.mean(dscore)), 4) if dscore else None,
           "per_frame": per, "argv": sys.argv}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "per_frame"}, indent=1))


if __name__ == "__main__":
    main()
