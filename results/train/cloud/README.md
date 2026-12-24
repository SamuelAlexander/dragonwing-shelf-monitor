# Cloud training run, 2026-12-10

RunPod secure-cloud RTX 4090 ($0.89/h, 21 vCPU), image runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04
(torch 2.4.1+cu124). Pod up 09:26:40 to 12:42:30 UTC (3.26 h, about $2.90; plus $0.04 for a community
pod that never reported SSH and was deleted).

    WORKERS=16 bash scripts/cloud_train.sh 40 32

- About 30 min streaming SKU-110K from its S3 tarball (network-bound at about 6.7 MB/s).
- YOLOX-s, 640 px, 40 epochs, batch 32, 10,240 iterations at 0.75 s each (2.1 h). Log: `train.log`, `train_log.csv`.
- Val AP50 every 5 epochs (`val_log.csv`): 0.827 at epoch 4, 0.864 by epoch 24, 0.865 at 39 (flat from 24).
- Test split, 2,935 images (test_274.jpg is truncated in the tarball and skipped), best checkpoint (epoch 39), COCO-style with up to 300 detections:
  **AP50 0.895**, AP 0.548, AP75 0.612 (`test_eval.json`). The aim was an AP50 of 0.85.

Checkpoints and the 82 MB detection dump stay out of git.
