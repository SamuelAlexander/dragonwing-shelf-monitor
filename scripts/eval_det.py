"""COCO-style AP of a trained checkpoint on a SKU-110K split (the README's number is the full test split).

    python scripts/eval_det.py --data ~/Datasets/sku110k --ckpt results/train/cloud/best.pth \
        --split test --out results/train/cloud/test_eval.json
"""
import argparse, json, os, sys, time
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train import evaluate  # noqa: E402
from yolox.exp import get_exp  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--device", default="")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = a.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    ck = torch.load(os.path.expanduser(a.ckpt), map_location="cpu")
    exp = get_exp(exp_name=ck["args"]["model"])
    exp.num_classes = 1
    model = exp.get_model()
    model.load_state_dict(ck["model"])
    model.to(dev).eval()
    t0 = time.time()
    det_json = a.out.replace(".json", "_dets.json")
    res = evaluate(model, os.path.expanduser(a.data), a.split, a.size, dev, out_json=det_json)
    out = {"split": a.split, "ckpt": a.ckpt, "epoch": ck.get("epoch"), "size": a.size, "AP": res[0], "AP50": res[1],
           "AP75": res[2], "max_dets": 300, "conf": 0.05, "nms": 0.5, "device": dev,
           "seconds": round(time.time() - t0, 1), "argv": sys.argv}
    json.dump(out, open(a.out, "w"), indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
