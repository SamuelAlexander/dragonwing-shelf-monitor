#!/bin/bash
# Every board number in the README, from one run on the IQ-9075. The author's own script; it
# expects on the board, in BOARD_DIR: this repository, venv/ (a Python environment that runs
# scripts/bench.py with the QNN delegate), clips/shelves6.mp4, clips/test20.mp4 and
# clips/test_1217.jpg, and mosquitto. Run it from the computer:
#   BOARD=<ssh address> BOARD_DIR=<folder> bash scripts/board_cloud_slot.sh
# Syncs the scripts and the trained models; pins the CPU governor on every core; runs the
# IMSDK pipeline on the NPU over test20 and three times over the demo clip (alerts on, sent to
# the board's own MQTT broker, with a subscriber writing down what arrives); then times the
# model alone, five set-ups in turn, three rounds. Always puts the governor back and removes
# the container, then copies the results here and diffs the NPU's boxes against the float run.
set -eu
cd "$(dirname "$0")/.."
B=${BOARD:-iq9075}; R=${BOARD_DIR:-projects/dragonwing-shelf-monitor}
rsync -a models/shelf_yolox_s_cloud_float.tflite models/shelf_yolox_s_cloud_w8a8.tflite "$B:$R/models/"
rsync -a --exclude __pycache__ scripts/ "$B:$R/scripts/"
ssh "$B" "cd $R && bash -s" <<'REMOTE'
set -eu
W8=models/shelf_yolox_s_cloud_w8a8.tflite; FL=models/shelf_yolox_s_cloud_float.tflite
gov() { echo "$1" | sudo tee /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor >/dev/null; }
soc() { cat /sys/class/thermal/thermal_zone*/temp 2>/dev/null | sort -n | tail -1; }
SUB=
trap 'gov schedutil; [ -z "$SUB" ] || kill $SUB 2>/dev/null || true; sudo docker rm -f shelf21 >/dev/null 2>&1 || true; echo "governor $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"' EXIT
mkdir -p results/npu
sudo rm -rf results/events-cloud results/bench results/bench_log.csv && mkdir -p results/bench results/events-cloud   # this run only
{ date -u +%FT%TZ; uname -r; echo "idle: hottest zone $(soc) mC, load $(cut -d' ' -f1-3 /proc/loadavg)"; } | tee results/bench/board_env.log
gov performance
bash scripts/board_run.sh clips/test20.mp4 results/npu/test20_cloud_npu.jsonl --model $W8 >/dev/null 2>&1 </dev/null
mosquitto_sub -h 127.0.0.1 -t shelf/out_of_stock -v > results/events-cloud/mqtt_received.log & SUB=$!
sleep 1
bash scripts/board_run.sh clips/shelves6.mp4 results/npu/shelves6_cloud_npu.jsonl --model $W8 \
  --events results/events-cloud --cut-every 120 --mqtt 127.0.0.1:1883 2>&1 </dev/null | grep -E '"(frames|end_to_end_fps|python_ms|events|mqtt_failed)|MQTT|rror' || true
sleep 1; kill $SUB; SUB=
for k in 2 3; do
  bash scripts/board_run.sh clips/shelves6.mp4 results/bench/e2e_run$k.jsonl --model $W8 \
    --events /tmp/shelf-events-$k --cut-every 120 2>&1 </dev/null | grep -E '"(end_to_end_fps|python_ms|events)|rror' || true
done
for r in 1 2 3; do
  for c in "htp default" "htp 1" "htp 2" "cpu $FL" "cpu $W8"; do
    set -- $c
    if [ "$1" = htp ]; then
      a="--model $W8 --backend htp --label r$r-npu-w8a8-$2"; [ "$2" = default ] || a="$a --perf $2"
    else
      k=w8a8; [ "$2" = "$FL" ] && k=float; a="--model $2 --backend cpu --threads 8 --label r$r-cpu-$k-8t"
    fi
    venv/bin/python scripts/bench.py $a --image clips/test_1217.jpg 2>/dev/null </dev/null | grep '^{' || true
  done
done
echo "after: hottest zone $(soc) mC" | tee -a results/bench/board_env.log
REMOTE
rsync -a "$B:$R/results/npu/" results/npu/
rsync -a --delete "$B:$R/results/events-cloud/" results/events-cloud/
rsync -a "$B:$R/results/bench/" results/bench/
rsync -a "$B:$R/results/bench_log.csv" results/bench_log.csv
.venv/bin/python scripts/compare_npu.py results/npu/test20_cloud_mac_cpu_float.jsonl results/npu/test20_cloud_npu.jsonl \
  --out results/npu/cloud_diff.json | tail -1
