# Board numbers, 2026-12-24

IQ-9075 EVK, Ubuntu 24.04 (kernel 6.8.0-1093-qcom), QIM SDK 2.1 container (tag `2.1.0`, built 2026-10-16, digest
`sha256:92fe270aeda45040d20d500a299d0b24114beadd824bd4873cd7bb724a799f4e`), CPU governor pinned to
`performance` on every core. Model: the trained YOLOX-s, w8a8, 640 x 640 input. The hottest thermal
zone read 48.7 C before the run and 55.4 C after it (`board_env.log`). One command does all of it, on
a board prepared as the top of the script says (the end-to-end runs were then repeated by hand, below):

    BOARD=<board> BOARD_DIR=<folder> bash scripts/board_cloud_slot.sh

## Inference alone (`scripts/bench.py`, 5 warm-up and 50 timed runs, `../bench_log.csv`)

Input: test_1217.jpg letterboxed to 640. Timed: copying the input in, plus invoke. Five set-ups in turn,
three rounds; each row is the round with the middle mean.

| Set-up | Mean ms | p50 | p90 | Means of the three rounds |
|---|---|---|---|---|
| NPU, `htp_performance_mode` 2 (burst) | 10.93 | 10.95 | 11.07 | 10.93 to 10.95 |
| NPU, mode 1 (sustained high) | 11.96 | 11.96 | 12.13 | 11.95 to 11.97 |
| NPU, mode not set | 17.42 | 17.41 | 17.79 | 17.39 to 18.07 |
| CPU, 8 threads, float | 121.84 | 120.80 | 125.46 | 120.62 to 122.35 |
| CPU, 8 threads, w8a8 | 35.50 | 35.27 | 36.18 | 35.28 to 36.19 |

`--perf burst` (a word) crashes the delegate with `std::invalid_argument: stoi`: the mode is a number.

## End to end (`scripts/shelf_frames.py`, NPU mode not set)

`shelves6.mp4`: 720 frames, 1440 x 1080 H.264, six SKU-110K test photos with a slow zoom. Decode, resize,
NPU, boxes, rows, gaps, the emptiness check and the alerts. These three runs are from 06:27 UTC, started by hand after a fix
to the alert timer, with the governor set to `performance` again and the same `board_run.sh` lines writing to other folders; the boxes and gaps are byte for byte those of the 06:00 UTC run (hottest zone 47.9 C before).

| Run | FPS | Python ms a frame | Alerts | Summary |
|---|---|---|---|---|
| 1, alerts over MQTT | 55.20 | 10.04 | 33 (33 received) | `../npu/shelves6_cloud_npu_summary.json` |
| 2 | 55.23 | 9.98 | 33 | `e2e_run2_summary.json` |
| 3 | 55.23 | 10.16 | 33 | `e2e_run3_summary.json` |

Boxes against the float model on the computer, 20 test photos, two frames each: 4,143 of 4,192 matched at
IoU 0.5 (98.8%), at most 251 boxes in a frame, and 514 of the NPU's 4,657 boxes have no match in the
float run (`../npu/cloud_diff.json`).
