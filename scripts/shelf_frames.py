#!/usr/bin/env python3
"""Shelf gaps from a video file on the IQ-9075: decode, pre-process and the detector in
IMSDK on the NPU; box decoding, rows and gaps in Python. One JSON line per frame.

Runs inside the QIM SDK 2.1 container. The pipeline:

  file -> v4l2h264dec -> tee -+-> qtimlvconverter -> qtimltflite (NPU) -> appsink (raw tensors)
                              +-> videoconvert/videoscale (small BGR copy) -> appsink (pixels for
                                  the emptiness check, which looks only inside candidate gaps)

Why raw tensors: `qtimlpostprocess` keeps at most 50 detections a frame, and a SKU-110K shelf
photo holds 137 at the median. qtimltflite's output buffer holds every output, concatenated and
dequantized to FLOAT32, so Python reads boxes [N, 4] and scores [N] directly.

usage: shelf_frames.py VIDEO OUT.jsonl [--model M.tflite] [--cpu] [--conf 0.3]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time

import numpy as np
import gi
gi.require_version("Gst", "1.0")
gi.require_version("GstPbutils", "1.0")
from gi.repository import Gst, GstPbutils, GLib  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shelf import all_gaps, check_empty, find_gaps  # noqa: E402
from detect import nms  # noqa: E402
from alerts import GapTracker, event, gap_dicts, publisher  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QNN = ("delegate=external external-delegate-path=libQnnTFLiteDelegate.so "
       "external-delegate-options=QNNExternalDelegate,backend_type=htp;")


def build(video: str, model: str, cpu: bool, pw: int, ph: int) -> str:
    dlg = "" if cpu else QNN
    return f"""
filesrc location={video} ! qtdemux name=dmx dmx.video_0 ! queue ! h264parse
 ! v4l2h264dec capture-io-mode=dmabuf output-io-mode=dmabuf ! video/x-raw,format=NV12 ! queue ! tee name=t1
t1. ! queue ! videoconvert n-threads=4 ! videoscale ! video/x-raw,format=BGR,width={pw},height={ph}
 ! appsink name=pix emit-signals=true sync=false async=false max-buffers=0
t1. ! queue ! qtimlvconverter mode=image-batch-non-cumulative ! queue
 ! qtimltflite model={model} {dlg} ! queue
 ! appsink name=raw emit-signals=true sync=false async=false max-buffers=0
"""


def split_outputs(data: bytes, n_anchors: int):
    """boxes [N, 4], scores [N] from the concatenated float32 outputs: the three heads'
    boxes, then their scores, in the model's output order (export_aihub.py)."""
    v = np.frombuffer(data, np.float32)
    if v.size != 5 * n_anchors:
        raise ValueError(f"expected {5 * n_anchors} floats, got {v.size}")
    return v[: 4 * n_anchors].reshape(-1, 4), v[4 * n_anchors: 5 * n_anchors]


def decode(boxes, scores, scale, conf, nms_thr):
    m = scores >= conf
    b, s = boxes[m], scores[m]
    if len(b) == 0:
        return np.zeros((0, 5), np.float32)
    k = nms(b, s, nms_thr)
    return np.c_[b[k] / scale, s[k]].astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("out")
    ap.add_argument("--model", default=os.path.join(ROOT, "models", "shelf_yolox_s_cloud_w8a8.tflite"))
    ap.add_argument("--size", type=int, default=640, help="model input side")
    ap.add_argument("--cpu", action="store_true", help="qtimltflite without the QNN delegate")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--empty-thr", type=float, default=0.047)
    ap.add_argument("--pix-height", type=int, default=720, help="height of the BGR copy for the emptiness check")
    ap.add_argument("--events", help="folder for alert events and snapshots (off when not given)")
    ap.add_argument("--hold", type=float, default=2.0, help="seconds a gap must persist before it alerts")
    ap.add_argument("--grace", type=float, default=0.5, help="seconds a gap may vanish and still count")
    ap.add_argument("--cut-every", type=int, default=0, metavar="FRAMES", help="the clip shows another shelf every FRAMES frames: start the alert timers afresh")
    ap.add_argument("--mqtt", metavar="HOST[:PORT]", help="publish each alert to this broker")
    ap.add_argument("--topic", default="shelf/out_of_stock")
    a = ap.parse_args()

    Gst.init(None)
    info = GstPbutils.Discoverer.new(10 * Gst.SECOND).discover_uri("file://" + os.path.abspath(a.video))
    vs = info.get_video_streams()[0]
    W, H = vs.get_width(), vs.get_height()
    # qtimlvconverter keeps the aspect ratio and pads right/bottom, like our letterbox
    # (checked against the CPU run in compare_npu.py, not assumed)
    scale = a.size / max(W, H)
    n_anchors = sum((a.size // s) ** 2 for s in (8, 16, 32))

    pw = int(round(W * a.pix_height / H / 4) * 4)     # GStreamer pads BGR rows to 4 bytes; a multiple of 4 needs none
    ph = a.pix_height
    f_pix = ph / H                  # frame pixels -> BGR copy pixels
    pending = {}                    # pts -> {"raw": bytes, "pix": ndarray}
    caps_seen = {}
    out = open(a.out, "w")
    stats = {"frames": 0, "py_s": 0.0, "mqtt_failed": 0}
    lock = threading.Lock()         # the two appsinks call back from different threads
    trk = GapTracker(a.hold, a.grace) if a.events else None
    pub = publisher(a.mqtt, a.topic) if a.events else None
    events = []
    if a.events:
        import cv2
        os.makedirs(os.path.join(a.events, "snapshots"), exist_ok=True)
        ev_log = open(os.path.join(a.events, "events.jsonl"), "w")

    def process(pts, raw, pix):
        t = time.perf_counter()
        b, s_ = split_outputs(raw, n_anchors)
        det = decode(b, s_, scale, a.conf, a.nms)
        rows, tilt = find_gaps(det[:, :4])
        # the check works on the small copy: scale gap boxes into it, then back
        for r in rows:
            for g in r.gaps:
                g.x1, g.y1, g.x2, g.y2 = g.x1 * f_pix, g.y1 * f_pix, g.x2 * f_pix, g.y2 * f_pix
        dropped = check_empty(pix, rows, a.empty_thr)
        gaps = all_gaps(rows)
        for g in gaps + dropped:
            g.x1, g.y1, g.x2, g.y2 = g.x1 / f_pix, g.y1 / f_pix, g.x2 / f_pix, g.y2 / f_pix
        fmt = lambda g: [round(float(g.x1), 1), round(float(g.y1), 1), round(float(g.x2), 1), round(float(g.y2), 1), int(g.row), round(float(g.slots), 2)]  # noqa: E731
        out.write(json.dumps({
            "frame": stats["frames"], "pts": pts, "boxes": det.round(1).tolist(),
            "rows": len(rows), "tilt": round(float(tilt), 4), "row_idx": [[int(i) for i in r.idx] for r in rows],
            "gaps": [fmt(g) for g in gaps], "rejected": [fmt(g) for g in dropped]}) + "\n")
        if trk is not None:
            sec = pts / Gst.SECOND
            if a.cut_every and stats["frames"] % a.cut_every == 0:
                trk.cut()
            for tr in trk.update(sec, gap_dicts(det.tolist(), [r.idx.tolist() for r in rows], [fmt(g) for g in gaps])):
                name = f"gap{tr.id:03d}_f{stats['frames']:05d}.jpg"
                snap = pix.copy()
                x1, y1, x2, y2 = (int(v * f_pix) for v in tr.box)
                cv2.rectangle(snap, (x1, y1), (x2, y2), (60, 60, 230), 3)
                cv2.imwrite(os.path.join(a.events, "snapshots", name), snap)
                ev = event(tr, stats["frames"], sec, os.path.join("snapshots", name))
                ev_log.write(json.dumps(ev) + "\n")
                ev_log.flush()
                events.append(ev)
                if pub:
                    try:
                        pub(ev)
                    except Exception as e:     # a broker that went away must not cost a frame
                        stats["mqtt_failed"] += 1
                        print("MQTT publish failed:", e, file=sys.stderr)
        stats["frames"] += 1
        stats["py_s"] += time.perf_counter() - t

    def on_sample(sink, name):
        try:
            smp = sink.emit("pull-sample")
            caps_seen.setdefault(name, smp.get_caps().to_string())
            buf = smp.get_buffer()
            ok, m = buf.map(Gst.MapFlags.READ)
            data = bytes(m.data) if ok else b""
            if ok:
                buf.unmap(m)
            if name == "pix":
                data = np.frombuffer(data, np.uint8)[: pw * ph * 3].reshape(ph, pw, 3)
            with lock:
                p = pending.setdefault(buf.pts, {})
                p[name] = data
                ready = len(p) == 2
                if ready:
                    del pending[buf.pts]
                    process(buf.pts, p["raw"], p["pix"])
        except Exception:
            import traceback
            traceback.print_exc()
        return Gst.FlowReturn.OK

    pipe = Gst.parse_launch(build(os.path.abspath(a.video), os.path.abspath(a.model), a.cpu, pw, ph))
    for n in ("raw", "pix"):
        pipe.get_by_name(n).connect("new-sample", on_sample, n)
    loop = GLib.MainLoop()
    bus = pipe.get_bus()
    bus.add_signal_watch()
    err = []

    def on_msg(_, m):
        if m.type == Gst.MessageType.EOS:
            loop.quit()
        elif m.type == Gst.MessageType.ERROR:
            err.append(str(m.parse_error()))
            loop.quit()
    bus.connect("message", on_msg)
    t0 = time.perf_counter()
    pipe.set_state(Gst.State.PLAYING)
    loop.run()
    wall = time.perf_counter() - t0
    pipe.set_state(Gst.State.NULL)
    if err:
        sys.exit("pipeline error: " + err[0])

    out.close()
    summary = {"video": a.video, "model": a.model, "backend": "cpu" if a.cpu else "npu (QNN HTP, default perf mode)",
               "frames": stats["frames"], "unpaired": len(pending), "size": [W, H],
               "pipeline_wall_s": round(wall, 3),
               "end_to_end_fps": round(stats["frames"] / wall, 2) if wall else None,
               "python_ms_per_frame": round(1000 * stats["py_s"] / max(1, stats["frames"]), 2),
               "events": len(events) if trk else None, "mqtt_failed": stats["mqtt_failed"] if pub else None, "gap_tracks": trk.next_id if trk else None,
               "caps": caps_seen, "argv": sys.argv}
    json.dump(summary, open(os.path.splitext(a.out)[0] + "_summary.json", "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
