"""Mac-side twin of shelf_frames.py: run the detector over a clip with PyTorch or a TFLite
file on the CPU and write the same JSON lines (boxes, rows, gaps per frame).

    python scripts/clip_frames.py CLIP.mp4 OUT.jsonl --ckpt results/train/run1/best.pth
    python scripts/clip_frames.py CLIP.mp4 OUT.jsonl --tflite models/shelf_yolox_s_cloud_float.tflite
"""
import argparse
import json
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect import TFLiteRunner, TorchRunner, decode  # noqa: E402
from shelf import all_gaps, check_empty, find_gaps  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--ckpt")
    ap.add_argument("--tflite")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--device", help="torch device (default: mps if available)")
    ap.add_argument("--every", type=int, default=1, help="run on every Nth frame")
    ap.add_argument("--empty-thr", type=float, default=0.047, help="edge density below which a gap looks empty (audit 1)")
    ap.add_argument("--boxes-from", help="reuse the boxes of an earlier run's JSONL (no detector): re-runs only rows, gaps and the emptiness check")
    a = ap.parse_args()
    if a.boxes_from:
        stored = {r["frame"]: np.array(r["boxes"], np.float32).reshape(-1, 5) for r in map(json.loads, open(a.boxes_from))}
    else:
        run = TFLiteRunner(a.tflite) if a.tflite else TorchRunner(a.ckpt, a.size, device=a.device)
    cap = cv2.VideoCapture(a.video)
    t0 = time.perf_counter()
    i = n = 0
    with open(a.out, "w") as f:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i % a.every == 0:
                if a.boxes_from:
                    det = stored[i]
                else:
                    b, s, sc = run(frame)
                    det = decode(b, s, sc, a.conf, a.nms)
                rows, tilt = find_gaps(det[:, :4])
                dropped = check_empty(frame, rows, a.empty_thr)
                gaps = all_gaps(rows)
                f.write(json.dumps({
                    "frame": i, "boxes": det.round(1).tolist(), "rows": len(rows), "tilt": round(float(tilt), 4),
                    "row_idx": [[int(i) for i in r.idx] for r in rows],
                    "gaps": [[round(float(g.x1), 1), round(float(g.y1), 1), round(float(g.x2), 1), round(float(g.y2), 1), int(g.row), round(float(g.slots), 2)]
                             for g in gaps],
                    "rejected": [[round(float(g.x1), 1), round(float(g.y1), 1), round(float(g.x2), 1), round(float(g.y2), 1), int(g.row), round(float(g.slots), 2)]
                                 for g in dropped]}) + "\n")
                n += 1
            i += 1
    print(f"{n} frames in {time.perf_counter() - t0:.1f} s -> {a.out}")


if __name__ == "__main__":
    main()
