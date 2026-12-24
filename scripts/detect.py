"""Run the shelf detector over a split (PyTorch on the Mac, or a TFLite file) and save every
image's boxes as JSON: {image: [[x1, y1, x2, y2, score], ...]} in the image's own pixels.

    python scripts/detect.py --ckpt results/train/run1/best.pth --split test --out results/det/test.json
    python scripts/detect.py --tflite models/shelf_yolox_s_cloud_w8a8.tflite --names a.jpg b.jpg --out x.json

Boxes are filtered at --conf and de-duplicated with class-agnostic NMS at --nms (the same
settings the IMSDK app uses).
"""
import argparse
import json
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sku import letterbox, load_split, photo_path  # noqa: E402


def nms(boxes, scores, thr):
    order = np.argsort(-scores)
    keep = []
    area = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    while len(order):
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(boxes[i, 0], boxes[order[1:], 0])
        yy1 = np.maximum(boxes[i, 1], boxes[order[1:], 1])
        xx2 = np.minimum(boxes[i, 2], boxes[order[1:], 2])
        yy2 = np.minimum(boxes[i, 3], boxes[order[1:], 3])
        inter = np.clip(xx2 - xx1, 0, None) * np.clip(yy2 - yy1, 0, None)
        iou = inter / (area[i] + area[order[1:]] - inter + 1e-9)
        order = order[1:][iou <= thr]
    return np.array(keep, int)


def decode(boxes, scores, s, conf, nms_thr):
    """Model outputs (input pixels) -> filtered boxes in image pixels, with scores."""
    m = scores >= conf
    b, sc = boxes[m], scores[m]
    if len(b) == 0:
        return np.zeros((0, 5), np.float32)
    k = nms(b, sc, nms_thr)
    return np.c_[b[k] / s, sc[k]].astype(np.float32)


class TorchRunner:
    def __init__(self, ckpt, size, model="yolox-s", device=None):
        import torch
        import yolox_compat  # noqa: F401
        from export_aihub import build
        self.torch = torch
        self.dev = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.net = build(ckpt, size, model).to(self.dev)
        self.size = size

    def __call__(self, img_bgr):
        lb, s = letterbox(img_bgr, self.size)
        x = self.torch.from_numpy(lb[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255).to(self.dev)
        with self.torch.no_grad():
            out = self.net(x)
        b = self.torch.cat(out[:3], 1)[0]
        sc = self.torch.cat(out[3:], 1)[0]
        return b.cpu().numpy(), sc.cpu().numpy(), s


class TFLiteRunner:
    """CPU TFLite (ai-edge-litert or tflite_runtime). Input layout read from the model."""

    def __init__(self, path, threads=8):
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tflite_runtime.interpreter import Interpreter
        self.it = Interpreter(model_path=path, num_threads=threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        self.out = {d["name"]: d for d in self.it.get_output_details()}
        shp = self.inp["shape"]
        self.nchw = shp[1] == 3
        self.size = int(shp[2])

    def _deq(self, d):
        v = self.it.get_tensor(d["index"])
        sc, zp = d["quantization"]
        return (v.astype(np.float32) - zp) * sc if sc else v.astype(np.float32)

    def __call__(self, img_bgr):
        lb, s = letterbox(img_bgr, self.size)
        x = lb[..., ::-1].astype(np.float32) / 255
        x = x.transpose(2, 0, 1)[None] if self.nchw else x[None]
        sc, zp = self.inp["quantization"]
        if self.inp["dtype"] != np.float32:
            x = np.clip(np.round(x / sc + zp), np.iinfo(self.inp["dtype"]).min,
                        np.iinfo(self.inp["dtype"]).max).astype(self.inp["dtype"])
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        # per-head outputs (export_aihub.py): boxes by head, then scores by head, largest head first
        outs = list(self.out.values())
        bx = sorted((d for d in outs if len(d["shape"]) == 3), key=lambda d: -d["shape"][1])
        sc = sorted((d for d in outs if len(d["shape"]) == 2 and d["dtype"] != np.uint8), key=lambda d: -d["shape"][1])
        return (np.concatenate([self._deq(d)[0] for d in bx]),
                np.concatenate([self._deq(d)[0] for d in sc]), s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--tflite")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--split", default="test")
    ap.add_argument("--names", nargs="*", help="dataset photos by name, or paths to your own")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--nms", type=float, default=0.45)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    data = os.path.expanduser(a.data)
    run = TFLiteRunner(a.tflite) if a.tflite else TorchRunner(a.ckpt, a.size)
    names = a.names or sorted(load_split(data, a.split))
    if a.limit:
        names = names[: a.limit]
    res = {}
    for i, n in enumerate(names):
        b, s, sc = run(cv2.imread(photo_path(data, n)))
        res[n] = decode(b, s, sc, a.conf, a.nms).round(2).tolist()
        if i % 200 == 0:
            print(i, n, len(res[n]), "boxes", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump({"args": vars(a), "argv": sys.argv, "detections": res}, open(a.out, "w"))
    print("wrote", a.out, len(res), "images")


if __name__ == "__main__":
    main()
