"""Compile the trained shelf detector for the IQ-9075 with Qualcomm AI Hub: float and w8a8
TFLite, with the box decoding inside the graph, laid out like AI Hub's own YOLOX export.

Inputs and outputs:
  image          [1, 3, S, S]   float RGB 0-1 (the model multiplies by 255 itself)
  boxes_8/16/32  [1, n_k, 4]    x1, y1, x2, y2 in input pixels, one tensor per head
  scores_8/16/32 [1, n_k]       objectness x class score (one class, `product`)
Read back to back, the six outputs are boxes [N, 4] followed by scores [N].

    python scripts/export_aihub.py --ckpt results/train/run1/best.pth --size 640 \
        --calib 32 --out models/
"""
import argparse
import json
import os
import random
import sys

import cv2
import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sku import letterbox, load_split  # noqa: E402
from yolox.exp import get_exp  # noqa: E402
from yolox.models.network_blocks import SiLU  # noqa: E402
from yolox.utils import replace_module  # noqa: E402


class ShelfDetector(nn.Module):
    """YOLOX with split box and score outputs (they quantize separately, as in AI Hub's
    wrapper) and the decode to xyxy boxes inside the graph."""

    def __init__(self, model, size):
        super().__init__()
        self.m = replace_module(model, nn.SiLU, SiLU)
        grids, strides = [], []
        for s in self.m.head.strides:
            n = size // s
            yv, xv = torch.meshgrid(torch.arange(n), torch.arange(n), indexing="ij")
            grids.append(torch.stack((xv, yv), 2).view(1, -1, 2).float())
            strides.append(torch.full((1, n * n, 1), float(s)))
        self.register_buffer("grids", torch.cat(grids, 1))
        self.register_buffer("strides", torch.cat(strides, 1))

    def forward(self, image):
        """Six outputs, one box and one score tensor per head (strides 8, 16, 32), and no
        concat in the graph. In a w8a8 graph a concat gets one int8 scale, and AI Hub's
        quantizer took it from the stride-32 input: with finished scores every score came
        out <= 0.00094, with logits every positive logit was clipped to 0 (score <= 0.5).
        Concatenated in this order the outputs are exactly [N, 4] boxes then [N] scores."""
        h = self.m.head
        feats = self.m.backbone(image * 255)
        boxes, scores = [], []
        off = 0
        for k, x in enumerate(feats):
            x = h.stems[k](x)
            reg = h.reg_convs[k](x)
            r = h.reg_preds[k](reg).flatten(2).permute(0, 2, 1)
            n = r.shape[1]
            g, st = self.grids[:, off:off + n], self.strides[:, off:off + n]
            off += n
            xy = (r[..., :2] + g) * st
            wh = torch.exp(r[..., 2:]) * st
            boxes.append(torch.cat([xy - wh / 2, xy + wh / 2], -1))
            o = h.obj_preds[k](reg).sigmoid()
            c = h.cls_preds[k](h.cls_convs[k](x)).sigmoid()
            scores.append((o * c).flatten(1))
        return (*boxes, *scores)


def build(ckpt, size, model_name="yolox-s"):
    exp = get_exp(exp_name=model_name)
    exp.num_classes = 1
    m = exp.get_model()
    sd = torch.load(ckpt, map_location="cpu", weights_only=False)["model"]
    m.load_state_dict(sd)
    m.eval()
    return ShelfDetector(m, size).eval()


def to_input(img_bgr, size):
    lb, s = letterbox(img_bgr, size)
    return (lb[..., ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0), s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--model", default="yolox-s")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--data", default="~/Datasets/sku110k")
    ap.add_argument("--calib", type=int, default=32)
    ap.add_argument("--out", default="models")
    ap.add_argument("--name", default="shelf_yolox_s")
    a = ap.parse_args()
    import qai_hub as hub

    os.makedirs(a.out, exist_ok=True)
    det = build(a.ckpt, a.size, a.model)
    x = torch.rand(1, 3, a.size, a.size)
    traced = torch.jit.trace(det, x, check_trace=False)
    device = hub.Device(attributes="chipset:qualcomm-qcs9075")
    spec = {"image": ((1, 3, a.size, a.size), "float32")}
    names = "boxes_8,boxes_16,boxes_32,scores_8,scores_16,scores_32"
    log = {"ckpt": a.ckpt, "size": a.size, "argv": sys.argv}

    onnx_job = hub.submit_compile_job(model=traced, input_specs=spec, device=device,
                                      options=f"--target_runtime onnx --output_names {names}",
                                      name=f"{a.name}-onnx")
    log["onnx_job"] = onnx_job.job_id
    float_job = hub.submit_compile_job(model=traced, input_specs=spec, device=device,
                                       options=f"--target_runtime tflite --output_names {names}",
                                       name=f"{a.name}-float")
    log["float_job"] = float_job.job_id
    print("jobs", log, flush=True)

    # calibration: letterboxed shelf photos from the val split (never the test split)
    data = os.path.expanduser(a.data)
    val = sorted(load_split(data, "val"))
    pick = random.Random(0).sample(val, a.calib)
    calib = [to_input(cv2.imread(os.path.join(data, "images", n)), a.size)[0] for n in pick]
    log["calib_images"] = pick
    q_job = hub.submit_quantize_job(model=onnx_job.get_target_model(), calibration_data={"image": calib},
                                    weights_dtype=hub.QuantizeDtype.INT8, activations_dtype=hub.QuantizeDtype.INT8,
                                    name=f"{a.name}-w8a8")
    log["quantize_job"] = q_job.job_id
    w8_job = hub.submit_compile_job(model=q_job.get_target_model(), device=device,
                                    options="--target_runtime tflite", name=f"{a.name}-w8a8-tflite")
    log["w8a8_job"] = w8_job.job_id
    float_job.get_target_model().download(os.path.join(a.out, f"{a.name}_float.tflite"))
    w8_job.get_target_model().download(os.path.join(a.out, f"{a.name}_w8a8.tflite"))
    json.dump(log, open(os.path.join(a.out, f"{a.name}_aihub.json"), "w"), indent=1)
    print("done", log, flush=True)


if __name__ == "__main__":
    main()
