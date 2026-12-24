#!/bin/bash
# Run on the IQ-9075, from this repository's folder, after the board set-up in Step 5.
# Starts a QIM SDK 2.1 container with this folder mounted, then runs the pipeline on
# a clip and writes results/npu/. Usage: scripts/board_run.sh CLIP.mp4 OUT.jsonl [extra args]
set -eu
cd "$(dirname "$0")/.."
NAME=shelf21
IMAGE=artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:2.1.0   # the tested version; its digest: results/bench/README.md
if ! sudo docker ps --format '{{.Names}}' | grep -qx $NAME; then
  sudo docker rm -f $NAME >/dev/null 2>&1 || true
  sudo docker run -d --net host --env-file /etc/docker/env/qimsdk.env \
    -v "$PWD":/work -w /work --device qualcomm.com/device=qimsdk -h $NAME --name $NAME \
    --entrypoint sleep $IMAGE infinity
fi
# The container has no MQTT client: --mqtt needs paho-mqtt, installed once per container.
case " $* " in *" --mqtt "*)
  sudo docker exec $NAME sh -c 'python3 -c "import paho.mqtt" 2>/dev/null || pip3 install -q --break-system-packages --root-user-action=ignore "paho-mqtt>=2.0,<3"';;
esac
sudo docker exec $NAME python3 scripts/shelf_frames.py "$@"
