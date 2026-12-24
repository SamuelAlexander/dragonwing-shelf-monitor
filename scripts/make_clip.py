"""Turn SKU-110K test photos into a 4:3 H.264 clip that stands in for a fixed shelf camera.

Each photo is held for --seconds with a slow drift (a 2% zoom), so consecutive frames
differ slightly, as they do from a real camera, and the detector's frame-to-frame
stability shows. The photos are test-split images: the detector never trained on them.
A sidecar JSON records which photo and crop each frame comes from, so detections can be
mapped back to the photo's own labels.

    python scripts/make_clip.py --names test_1814.jpg test_1217.jpg --out test-data/shelves.mp4
"""
import argparse
import json
import os
import shutil
import subprocess
import sys

import cv2
import numpy as np


class FfmpegWriter:
    """Frames piped to ffmpeg. The OpenCV that pip installs on Linux cannot write H.264."""

    def __init__(self, out, fps, w, h):
        if not shutil.which("ffmpeg"):
            sys.exit("This OpenCV cannot write H.264. Install ffmpeg (sudo apt install ffmpeg) and run this again.")
        self.p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps),
                                   "-i", "-", "-c:v", "libx264", "-crf", "18", "-pix_fmt", "yuv420p", out], stdin=subprocess.PIPE)

    def write(self, frame):
        self.p.stdin.write(frame.tobytes())

    def release(self):
        self.p.stdin.close()
        if self.p.wait():
            sys.exit("ffmpeg failed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--center", nargs="*", type=float, default=[],
                    help="vertical center of each crop, 0-1 of the photo height (default 0.5)")
    ap.add_argument("--seconds", type=float, default=4.0)
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--size", default="1440x1080")
    ap.add_argument("--zoom", type=float, default=0.02)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ffmpeg", action="store_true", help="write with ffmpeg even where OpenCV can write H.264")
    a = ap.parse_args()
    W, H = map(int, a.size.split("x"))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    vw = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"avc1"), a.fps, (W, H))
    if a.ffmpeg or not vw.isOpened():
        vw.release()
        vw = FfmpegWriter(a.out, a.fps, W, H)
    side = []
    n = int(a.seconds * a.fps)
    for k, name in enumerate(a.names):
        img = cv2.imread(os.path.join(os.path.expanduser(a.data), "images", name))
        ih, iw = img.shape[:2]
        # largest 4:3 crop that fits, centered vertically on --center
        cw = min(iw, ih * W / H)
        ch = cw * H / W
        cy = (a.center[k] if k < len(a.center) else 0.5) * ih
        y0 = float(np.clip(cy - ch / 2, 0, ih - ch))
        x0 = (iw - cw) / 2
        for i in range(n):
            z = 1 + a.zoom * i / max(1, n - 1)
            w, h = cw / z, ch / z
            x, y = x0 + (cw - w) / 2, y0 + (ch - h) / 2
            M = np.array([[W / w, 0, -x * W / w], [0, H / h, -y * H / h]], np.float32)
            vw.write(cv2.warpAffine(img, M, (W, H), flags=cv2.INTER_AREA))
            side.append({"image": name, "crop": [round(x, 2), round(y, 2), round(w, 2), round(h, 2)]})
    vw.release()
    json.dump({"fps": a.fps, "size": [W, H], "frames": side}, open(os.path.splitext(a.out)[0] + ".json", "w"))
    print("wrote", a.out, len(side), "frames")


if __name__ == "__main__":
    main()
