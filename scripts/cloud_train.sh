#!/bin/bash
# Full training run on a rented CUDA GPU (tested target: one RTX 4090, PyTorch image).
# Run on the pod from a copy of this repo:
#   bash scripts/cloud_train.sh [epochs] [batch]
# It streams SKU-110K from its S3 tarball (12.2 GB, downscaled on the fly to 1280 px),
# installs YOLOX (Apache-2.0) without its build extras, times the first 100 steps, then
# trains and evaluates on the val split every few epochs. Copy results/train/cloud back.
set -euo pipefail
EPOCHS=${1:-40}
BATCH=${2:-32}
DATA=${DATA:-/workspace/sku110k}
OUT=results/train/cloud

nproc; nvidia-smi --query-gpu=name,memory.total --format=csv
python -m pip install -q loguru tabulate pycocotools opencv-python-headless thop ninja psutil
[ -d /workspace/YOLOX ] || git clone -q --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git /workspace/YOLOX
python -m pip install -q --no-build-isolation --no-deps -e /workspace/YOLOX

if [ ! -f "$DATA/annotations/annotations_test.csv" ]; then
  mkdir -p "$DATA"
  curl -s http://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz \
    | python scripts/fetch_sku110k.py "$DATA" 2> "$DATA/fetch.log"
fi
mkdir -p "$DATA/weights"
[ -f "$DATA/weights/yolox_s.pth" ] || curl -sL -o "$DATA/weights/yolox_s.pth" \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth

mkdir -p "$OUT"
python scripts/train.py --data "$DATA" --weights "$DATA/weights/yolox_s.pth" --model yolox-s \
  --size 640 --epochs "$EPOCHS" --batch "$BATCH" --workers "${WORKERS:-$(( $(nproc) - 2 ))}" --out "$OUT" \
  2>&1 | tee "$OUT/train.log"

# the best validation checkpoint on the full test split
python scripts/eval_det.py --data "$DATA" --ckpt "$OUT/best.pth" --split test --out "$OUT/test_eval.json" \
  2>&1 | tee "$OUT/test_eval.log"
echo CLOUD_TRAIN_DONE
