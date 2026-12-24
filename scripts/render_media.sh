#!/bin/bash
# Every GIF in the README and every video in media/, from scripts/clips.py. Needs the author's
# brand files (scripts/look.py), the demo clips and the board's log; no step of the guide does.
#   bash scripts/render_media.sh gifs|stills|launch|clips|cover
set -eu
cd "$(dirname "$0")/.."
PY=.venv/bin/python; CLIP=${SHELF_CLIP:-$HOME/Datasets/sku110k/clips/shelves6.mp4}
gif() { $PY scripts/clips.py "$1" --shape 4x3 --out "images/$2.gif" --width "$3" --gif-fps "$4" --colors "$5" 2>&1 | grep wrote; }
case "$1" in
gifs)
  gif live hero 720 8 200
  gif hold hold 720 6 256
  gif steps how-it-decides 720 5 256
  gif training training 720 5 256
  gif rows rows 720 10 256
  gif views views 720 5 256
  gif eightbit eight-bit 720 5 256
  gif plan planogram 800 5 256
  gif edges plain-or-busy 720 4 256
  gif stores stores 720 5 256
  gif race npu-cpu 720 10 128 ;;
stills)
  $PY scripts/render_diagram.py --clip "$CLIP" && mkdir -p media && mv images/how-it-works-phone.png media/
  $PY scripts/render_failures.py --out images/failure-types.jpg
  $PY scripts/render_quickstart.py out/first/test_2359.jpg images/quick-start.jpg      # after the quick start
  $PY scripts/render_charts.py --out images
  $PY scripts/render_audit.py --out images/audit-edges.png ;;
launch) for s in ${2:-16x9 4x3 4x5 9x16}; do $PY scripts/clips.py launch --shape "$s" --out "media/shelf-monitor-$s.mp4" 2>&1 | grep wrote; done ;;
clips) for s in ${2:-4x5 9x16}; do $PY scripts/clips.py all --shape "$s" --out media/clips 2>&1 | grep wrote; done ;;
cover) mkdir -p media/thumbs; $PY scripts/clips.py live --shape 4x3 --out media/thumbs/project-hub-cover.gif --width 560 --gif-fps 6 --colors 128 2>&1 | grep wrote ;;
esac
