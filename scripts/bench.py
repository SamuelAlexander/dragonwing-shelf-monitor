#!/usr/bin/env python3
"""Time the detector's invoke on the board: 5 warm-up runs, 50 timed runs, mean/p50/p90,
one row appended to results/bench_log.csv. The input is a real shelf photo (letterboxed
like the pipeline does), and the detections on it are counted as a sanity check. The first
invoke (graph preparation on the NPU) is timed separately and kept out of the stats.

    python3 scripts/bench.py --model models/shelf_yolox_s_cloud_w8a8.tflite --backend htp --perf 1 --image /tmp/test_1217.jpg --label npu-perf1
    python3 scripts/bench.py --model models/shelf_yolox_s_cloud_float.tflite --backend cpu --threads 8 --image /tmp/test_1217.jpg --label cpu-8t
"""
import argparse
import csv
import os
import sys
import time
from datetime import datetime, timezone

import cv2
import numpy as np
from ai_edge_litert.interpreter import Interpreter, load_delegate

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from detect import decode  # noqa: E402
from sku import letterbox  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--backend", required=True, choices=["cpu", "htp"])
    ap.add_argument("--perf", default=None, help="htp_performance_mode as a number: 1 sustained high, 2 burst (unset = the delegate's default)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--runs", type=int, default=50)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--image", required=True, help="a SKU-110K test photo copied to the board")
    ap.add_argument("--label", required=True)
    a = ap.parse_args()

    t0 = time.perf_counter()
    if a.backend == "cpu":
        it = Interpreter(model_path=a.model, num_threads=a.threads)
    else:
        opts = {"backend_type": "htp"}
        if a.perf:
            opts["htp_performance_mode"] = a.perf
        it = Interpreter(model_path=a.model, experimental_delegates=[load_delegate("libQnnTFLiteDelegate.so", options=opts)])
    it.allocate_tensors()
    inp = it.get_input_details()[0]
    outs = {o["name"]: o for o in it.get_output_details()}
    size = inp["shape"][1] if inp["shape"][-1] == 3 else inp["shape"][2]
    img = cv2.imread(a.image)
    lb, s = letterbox(img, size)
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    if inp["shape"][1] == 3:
        x = x.transpose(2, 0, 1)
    x = x[None]
    if inp["dtype"] != np.float32:
        sc, zp = inp["quantization"]
        x = np.clip(np.round(x / sc + zp), np.iinfo(inp["dtype"]).min, np.iinfo(inp["dtype"]).max).astype(inp["dtype"])
    it.set_tensor(inp["index"], x)
    t1 = time.perf_counter()
    it.invoke()
    first_ms = (time.perf_counter() - t1) * 1000
    load_ms = (t1 - t0) * 1000
    for _ in range(a.warmup):
        it.set_tensor(inp["index"], x)
        it.invoke()
    ts = []
    for _ in range(a.runs):
        t = time.perf_counter()
        it.set_tensor(inp["index"], x)
        it.invoke()
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)

    def deq(o):
        y = it.get_tensor(o["index"]).astype(np.float32)
        if o["dtype"] != np.float32 and o["quantization"][0]:
            y = (y - o["quantization"][1]) * o["quantization"][0]
        return y[0]
    bx = sorted((o for o in outs.values() if len(o["shape"]) == 3), key=lambda o: -o["shape"][1])
    sc = sorted((o for o in outs.values() if len(o["shape"]) == 2), key=lambda o: -o["shape"][1])
    det = decode(np.concatenate([deq(o) for o in bx]), np.concatenate([deq(o) for o in sc]), s, 0.3, 0.45)
    gov = open("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read().strip()
    row = {"date": datetime.now(timezone.utc).isoformat(timespec="seconds"), "label": a.label,
           "backend": a.backend, "perf_mode": a.perf or "default", "threads": a.threads if a.backend == "cpu" else "",
           "model": os.path.basename(a.model), "governor": gov, "runs": a.runs,
           "load_ms": f"{load_ms:.0f}", "first_invoke_ms": f"{first_ms:.1f}",
           "mean_ms": f"{ts.mean():.2f}", "p50_ms": f"{np.percentile(ts, 50):.2f}",
           "p90_ms": f"{np.percentile(ts, 90):.2f}", "image": os.path.basename(a.image), "detections": len(det)}
    print(row)
    log = os.path.join(ROOT, "results", "bench_log.csv")
    new = not os.path.exists(log)
    os.makedirs(os.path.dirname(log), exist_ok=True)
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


if __name__ == "__main__":
    main()
