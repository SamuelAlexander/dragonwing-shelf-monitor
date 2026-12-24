"""Out-of-stock alerts: a gap must stay on screen for --hold seconds before it raises one
event; a gap that shows up for a frame or two raises nothing.

GapTracker matches each frame's kept gaps to the gaps it already follows, by the overlap of
their boxes. It leaves the row number out: that shifts by one whenever the detector finds or
loses a row above. It forgets a gap unseen for --grace seconds and fires once per gap. For a
clip that jumps from shelf to shelf, --cut-every N starts afresh every N frames. Replay a
JSON-lines file from clip_frames.py or shelf_frames.py against its clip:

    python scripts/alerts.py results/clip/shelves6.jsonl ~/Datasets/sku110k/clips/shelves6.mp4 \
        --out results/events --mqtt 127.0.0.1:1883
"""
import argparse
import json
import os
import sys
from dataclasses import dataclass

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from shelf import iou  # noqa: E402


def covered(a, b):
    """The share of the smaller box that the other one covers."""
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    return max(w, 0) * max(h, 0) / min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))


@dataclass
class Track:
    id: int
    box: tuple          # x1, y1, x2, y2 in frame pixels
    row: int
    slots: float
    span: tuple         # (start, end) along the row, in product widths from its left end
    first: float        # seconds
    last: float
    hits: int = 1
    fired: bool = False
    copy: bool = False  # another row's box for a space already followed: never alerts


class GapTracker:
    def __init__(self, hold=2.0, grace=0.5, thr=0.3, copy=0.4):
        self.hold, self.grace, self.thr, self.copy = hold, grace, thr, copy
        self.tracks, self.next_id = [], 0

    def cut(self):
        """The camera now looks at another shelf: follow none of the old gaps."""
        self.tracks = []

    def update(self, t, gaps):
        """gaps: list of dicts with box, row, slots, span. Returns the tracks that fire now."""
        pairs = sorted(((iou(tr.box, g["box"]), i, j) for i, tr in enumerate(self.tracks)
                        for j, g in enumerate(gaps)), reverse=True)
        used_t, used_g = set(), set()
        for v, i, j in pairs:
            if v < self.thr:
                break
            if i in used_t or j in used_g:
                continue
            used_t.add(i)
            used_g.add(j)
            tr, g = self.tracks[i], gaps[j]
            tr.box, tr.row, tr.slots, tr.span, tr.last = g["box"], g["row"], g["slots"], g["span"], t
            tr.hits += 1
        now = [tr.box for tr in self.tracks if t - tr.last <= self.grace]
        for j, g in enumerate(gaps):
            # two rows can report one space, in the same frame or in turn, and often at different
            # heights: the copy must not start a timer of its own
            if j not in used_g and all(covered(b, g["box"]) < self.copy for b in now):
                now.append(g["box"])
                self.tracks.append(Track(self.next_id, g["box"], g["row"], g["slots"], g["span"], t, t))
                self.next_id += 1
        self.tracks = [tr for tr in self.tracks if t - tr.last <= self.grace]
        # the copy's box can also start apart and drift over the first one: from then on it stays silent
        for i, old in enumerate(self.tracks):                    # oldest first
            for new in self.tracks[i + 1:]:
                if not old.copy and covered(old.box, new.box) >= self.copy:
                    new.copy = True
        fire = [tr for tr in self.tracks if not tr.fired and not tr.copy and tr.last == t and t - tr.first >= self.hold]
        for tr in fire:
            tr.fired = True
        return fire


def gap_dicts(boxes, row_idx, gaps):
    """Kept gaps ([x1, y1, x2, y2, row, slots] each) with their span along the row in
    product widths from the row's left end."""
    boxes = np.asarray(boxes, np.float32).reshape(-1, 5)[:, :4] if len(boxes) else np.zeros((0, 4), np.float32)
    out = []
    for x1, y1, x2, y2, row, slots in gaps:
        idx = row_idx[row] if row < len(row_idx) else []
        if len(idx):
            rb = boxes[idx]
            left, w = float(rb[:, 0].min()), float(np.median(rb[:, 2] - rb[:, 0]))
        else:
            left, w = 0.0, max(x2 - x1, 1.0)
        out.append({"box": (x1, y1, x2, y2), "row": row, "slots": slots,
                    "span": (round((x1 - left) / w, 1), round((x2 - left) / w, 1))})
    return out


def frame_gaps(rec):
    return gap_dicts(rec["boxes"], rec["row_idx"], rec["gaps"])


def event(tr, frame, t, snapshot):
    return {"event": "out_of_stock", "gap_id": tr.id, "frame": frame, "t": round(t, 2),
            "row": tr.row, "x_span": list(tr.span), "slots": tr.slots,
            "seen_for_s": round(t - tr.first, 2), "box": [round(v) for v in tr.box],
            "snapshot": snapshot}


def publisher(spec, topic):
    """A function that publishes one event as JSON: paho-mqtt if installed, else the
    mosquitto_pub command. Stops at once if the machine has neither."""
    if not spec:
        return None
    host, _, port = spec.partition(":")
    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        import shutil
        import subprocess
        if not shutil.which("mosquitto_pub"):
            sys.exit("--mqtt needs paho-mqtt (pip install paho-mqtt) or the mosquitto_pub command")
        return lambda msg: subprocess.run(["mosquitto_pub", "-h", host, "-p", port or "1883", "-q", "1",
                                           "-t", topic, "-m", json.dumps(msg)], check=True)
    c = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id="shelf-monitor")
    c.connect(host, int(port or 1883))
    c.loop_start()
    return lambda msg: c.publish(topic, json.dumps(msg), qos=1).wait_for_publish(5)


def main():
    import cv2
    import brand as T
    import draw

    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl")
    ap.add_argument("video")
    ap.add_argument("--out", required=True)
    ap.add_argument("--hold", type=float, default=2.0, help="seconds a gap must persist")
    ap.add_argument("--grace", type=float, default=0.5, help="seconds a gap may vanish and still count")
    ap.add_argument("--cut-every", type=int, default=0, metavar="FRAMES", help="the clip shows another shelf every FRAMES frames")
    ap.add_argument("--fps", type=float, help="video frame rate (read from the clip if not given)")
    ap.add_argument("--mqtt", metavar="HOST[:PORT]")
    ap.add_argument("--topic", default="shelf/out_of_stock")
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out, "snapshots"), exist_ok=True)
    cap = cv2.VideoCapture(a.video)
    fps = a.fps or cap.get(cv2.CAP_PROP_FPS) or 30.0
    pub = publisher(a.mqtt, a.topic)
    trk = GapTracker(a.hold, a.grace)
    events, seen, frames = [], 0, 0
    with open(a.jsonl) as f:
        recs = [json.loads(line) for line in f]
    for rec in recs:
        t = rec["frame"] / fps
        gaps = frame_gaps(rec)
        seen += len(gaps)
        frames += 1
        if a.cut_every and rec["frame"] % a.cut_every == 0:
            trk.cut()
        for tr in trk.update(t, gaps):
            cap.set(cv2.CAP_PROP_POS_FRAMES, rec["frame"])
            ok, img = cap.read()
            snap = os.path.join(a.out, "snapshots", f"gap{tr.id:03d}_f{rec['frame']:05d}.jpg")
            if ok:
                draw.fill(img, [tr.box], T.ALERT, 0.45, 4)
                cv2.imwrite(snap, img, [cv2.IMWRITE_JPEG_QUALITY, 85])
            ev = event(tr, rec["frame"], t, os.path.relpath(snap, a.out))
            events.append(ev)
            if pub:
                pub(ev)
            print(json.dumps(ev))
    short = trk.next_id - len(events)
    with open(os.path.join(a.out, "events.jsonl"), "w") as f:
        for ev in events:
            f.write(json.dumps(ev) + "\n")
    summary = {"argv": sys.argv, "frames": frames, "fps": fps, "hold_s": a.hold, "grace_s": a.grace, "cut_every": a.cut_every,
               "gap_detections": seen, "gap_tracks": trk.next_id, "events": len(events),
               "tracks_without_event": short, "mqtt": a.mqtt, "topic": a.topic}
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
