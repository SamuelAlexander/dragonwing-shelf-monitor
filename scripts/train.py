"""Train YOLOX (one class, `product`) on SKU-110K. Runs on CUDA, MPS or CPU.

A plain PyTorch loop around YOLOX's own model and loss (SimOTA), so the same script runs on
the Mac and on a rented GPU. Starts from the COCO checkpoint; the class head is re-initialised.

    python scripts/train.py --data ~/Datasets/sku110k --weights ~/Datasets/sku110k/weights/yolox_s.pth \
        --model yolox-s --size 640 --epochs 40 --batch 16 --out results/train/run1

Subset runs for a quick check: --limit 400 --epochs 3.
"""
import argparse, json, math, os, random, sys, time
import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import yolox_compat  # noqa: F401,E402  (patches YOLOX for MPS)
from yolox.exp import get_exp  # noqa: E402
from yolox.utils import postprocess  # noqa: E402
from sku import letterbox, load_split  # noqa: E402


class Shelves(torch.utils.data.Dataset):
    def __init__(self, data, split, size, train, limit=0, seed=0):
        self.data, self.size, self.train = data, size, train
        self.ann = load_split(data, split)
        self.names = sorted(self.ann)
        if limit:
            random.Random(seed).shuffle(self.names)
            self.names = sorted(self.names[:limit])

    def __len__(self):
        return len(self.names)

    def __getitem__(self, i):
        name = self.names[i]
        img = cv2.imread(os.path.join(self.data, "images", name))
        b = self.ann[name].copy()
        if self.train:
            h, w = img.shape[:2]
            # random crop of 55-100% of each side, keeping boxes whose centre stays inside
            cw, ch = int(w * random.uniform(0.55, 1)), int(h * random.uniform(0.55, 1))
            x0, y0 = random.randint(0, w - cw), random.randint(0, h - ch)
            img = img[y0:y0 + ch, x0:x0 + cw]
            b -= [x0, y0, x0, y0]
            c = (b[:, :2] + b[:, 2:]) / 2
            keep = (c[:, 0] > 0) & (c[:, 0] < cw) & (c[:, 1] > 0) & (c[:, 1] < ch)
            b = b[keep]
            b[:, [0, 2]] = b[:, [0, 2]].clip(0, cw)
            b[:, [1, 3]] = b[:, [1, 3]].clip(0, ch)
            if random.random() < 0.5:
                img = img[:, ::-1]
                b[:, [0, 2]] = cw - b[:, [2, 0]]
            hsv = cv2.cvtColor(np.ascontiguousarray(img), cv2.COLOR_BGR2HSV).astype(np.int16)
            hsv[..., 0] = (hsv[..., 0] + random.randint(-5, 5)) % 180
            hsv[..., 1:] = (hsv[..., 1:] * np.random.uniform(0.7, 1.3, 2)).clip(0, 255)
            img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        img, s = letterbox(np.ascontiguousarray(img), self.size)
        b = b * s
        wh = b[:, 2:] - b[:, :2]
        b = b[(wh > 2).all(1)]
        # YOLOX targets: class, cx, cy, w, h (pixels)
        t = np.zeros((len(b), 5), np.float32)
        t[:, 1:3] = (b[:, :2] + b[:, 2:]) / 2
        t[:, 3:5] = b[:, 2:] - b[:, :2]
        # RGB 0-255: IMSDK's qtimlvconverter and AI Hub's YOLOX wrapper both feed RGB
        # (the wrapper takes 0-1 and multiplies by 255 itself)
        x = torch.from_numpy(img[..., ::-1].transpose(2, 0, 1).astype(np.float32))
        return x, torch.from_numpy(t), name, s


class ModelEMA:
    """YOLOX's EMA: decay ramps up as 0.9998 * (1 - exp(-updates / tau)), so the average
    follows the model early on, and BatchNorm buffers are averaged too. tau is 2000 in
    YOLOX; short runs use a fifth of their length so the average still catches up."""

    def __init__(self, model, decay=0.9998, tau=2000):
        import copy
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.tau, self.updates = decay, tau, 0

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = self.decay * (1 - math.exp(-self.updates / self.tau))
        msd = model.state_dict()
        for k, v in self.module.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1 - d)
            else:
                v.copy_(msd[k])


def collate(batch):
    xs, ts, names, ss = zip(*batch)
    n = max(1, max(len(t) for t in ts))
    pad = torch.zeros(len(ts), n, 5)
    for i, t in enumerate(ts):
        pad[i, :len(t)] = t
    return torch.stack(xs), pad, names, ss


@torch.no_grad()
def evaluate(model, data, split, size, device, limit=0, out_json=None, conf=0.05, nms=0.5):
    """COCO-style AP over the split; returns (AP, AP50, AP75)."""
    from pycocotools.coco import COCO
    from pycocotools.cocoeval import COCOeval
    ds = Shelves(data, split, size, train=False, limit=limit)
    dl = torch.utils.data.DataLoader(ds, batch_size=8, num_workers=4, collate_fn=collate)
    model.eval()
    images, anns, dets = [], [], []
    for xs, _, names, ss in dl:
        outs = postprocess(model(xs.to(device)).float().cpu(), 1, conf, nms, class_agnostic=True)
        for name, s, o in zip(names, ss, outs):
            iid = len(images) + 1
            images.append({"id": iid, "file_name": name})
            for b in ds.ann[name]:
                anns.append({"id": len(anns) + 1, "image_id": iid, "category_id": 1, "iscrowd": 0,
                             "bbox": [float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                             "area": float((b[2] - b[0]) * (b[3] - b[1]))})
            if o is None:
                continue
            o = o.numpy()
            for r in o:
                x1, y1, x2, y2 = r[:4] / s
                dets.append({"image_id": iid, "category_id": 1, "bbox": [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                             "score": float(r[4] * r[5])})
    gt = COCO()
    gt.dataset = {"images": images, "annotations": anns, "categories": [{"id": 1, "name": "product"}]}
    gt.createIndex()
    if out_json:
        json.dump(dets, open(out_json, "w"))
    if not dets:
        return 0.0, 0.0, 0.0
    dt = gt.loadRes(dets)
    ev = COCOeval(gt, dt, "bbox")
    ev.params.maxDets = [1, 10, 300]   # SKU-110K convention: up to 300 per image
    ev.evaluate(); ev.accumulate()
    model.train()
    # precision[T, R, K, A, M]: IoU thresholds .50:.05:.95, recall points, class, area "all", maxDets 300
    p = ev.eval["precision"][:, :, 0, 0, -1]

    def ap(x):
        x = x[x > -1]
        return float(x.mean()) if x.size else 0.0
    return ap(p), ap(p[0]), ap(p[5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--weights", default="")
    ap.add_argument("--model", default="yolox-s")
    ap.add_argument("--size", type=int, default=640)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=0.01 / 64)   # per image, YOLOX default
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--eval-limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="")
    args = ap.parse_args()
    args.data = os.path.expanduser(args.data)
    os.makedirs(args.out, exist_ok=True)
    dev = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    json.dump(vars(args) | {"device_used": dev, "argv": sys.argv}, open(f"{args.out}/args.json", "w"), indent=1)

    exp = get_exp(exp_name=args.model)
    exp.num_classes = 1
    model = exp.get_model()
    if args.weights:
        sd = torch.load(os.path.expanduser(args.weights), map_location="cpu")["model"]
        own = model.state_dict()
        sd = {k: v for k, v in sd.items() if k in own and v.shape == own[k].shape}
        model.load_state_dict(sd, strict=False)
        print(f"loaded {len(sd)}/{len(own)} tensors from {args.weights}")
    # get_model() already initialised the head's biases; the COCO objectness biases
    # loaded above are kept (re-initialising them throws away a useful prior)
    model.to(dev).train()
    ema = ModelEMA(model)

    ds = Shelves(args.data, "train", args.size, train=True, limit=args.limit)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch, shuffle=True, num_workers=args.workers,
                                     collate_fn=collate, drop_last=True, persistent_workers=args.workers > 0)
    g_bn, g_w, g_b = [], [], []
    for m in model.modules():
        if hasattr(m, "bias") and isinstance(m.bias, torch.nn.Parameter):
            g_b.append(m.bias)
        if isinstance(m, torch.nn.BatchNorm2d):
            g_bn.append(m.weight)
        elif hasattr(m, "weight") and isinstance(m.weight, torch.nn.Parameter):
            g_w.append(m.weight)
    lr = args.lr * args.batch
    opt = torch.optim.SGD([{"params": g_bn}, {"params": g_w, "weight_decay": 5e-4}, {"params": g_b}],
                          lr=lr, momentum=0.9, nesterov=True)
    iters = len(dl) * args.epochs
    ema.tau = min(2000, max(50, iters // 5))
    warm = min(len(dl) * 2, 1000)
    scaler = torch.amp.GradScaler("cuda", enabled=dev == "cuda")
    log = open(f"{args.out}/train_log.csv", "a")
    log.write("epoch,iter,loss,iou,obj,lr,sec_per_iter\n")
    it, t0 = 0, time.time()
    best = -1
    for ep in range(args.epochs):
        for xs, ts, _, _ in dl:
            f = it / warm if it < warm else 1.0
            cur = lr * (f ** 2 if it < warm else 0.5 * (1 + math.cos(math.pi * (it - warm) / max(1, iters - warm))) * 0.95 + 0.05)
            for gr in opt.param_groups:
                gr["lr"] = cur
            with torch.autocast("cuda", enabled=dev == "cuda"):
                out = model(xs.to(dev, non_blocking=True), ts.to(dev, non_blocking=True))
            loss = out["total_loss"]
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            ema.update(model)
            it += 1
            if it % 20 == 0 or it == 1:
                spi = (time.time() - t0) / it
                log.write(f"{ep},{it},{float(loss):.4f},{float(out['iou_loss']):.4f},{float(out['conf_loss']):.4f},{cur:.6f},{spi:.3f}\n")
                log.flush()
                print(f"ep {ep} it {it}/{iters} loss {float(loss):.3f} lr {cur:.5f} {spi:.2f}s/it "
                      f"eta {(iters - it) * spi / 3600:.1f} h", flush=True)
        torch.save({"model": ema.module.state_dict(), "epoch": ep, "args": vars(args)}, f"{args.out}/last.pth")
        if (ep + 1) % max(1, args.epochs // 8) == 0 or ep == args.epochs - 1:
            apv = evaluate(ema.module, args.data, "val", args.size, dev, limit=args.eval_limit)
            with open(f"{args.out}/val_log.csv", "a") as vf:
                vf.write(f"{ep},{apv[0]:.4f},{apv[1]:.4f},{apv[2]:.4f}\n")
            print(f"val ep {ep}: AP {apv[0]:.4f} AP50 {apv[1]:.4f} AP75 {apv[2]:.4f}", flush=True)
            if apv[0] > best:
                best = apv[0]
                torch.save({"model": ema.module.state_dict(), "epoch": ep, "args": vars(args), "val": apv},
                           f"{args.out}/best.pth")


if __name__ == "__main__":
    main()
