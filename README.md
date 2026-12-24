# Find the empty slots on a supermarket shelf with IMSDK

The IQ-9075's NPU finds every product and Python finds the holes between them, 55.2 FPS end to end on a 1440 x 1080 video.

**Author:** Samuel Alexander  
**Target:** Qualcomm Dragonwing IQ-9075 EVK, Ubuntu 24.04, QIM SDK 2.1 container  
**Model:** YOLOX-s (Megvii, Apache-2.0), trained on SKU-110K, compiled with Qualcomm AI Hub  
**Dataset:** SKU-110K (academic and non-commercial use)  
**Difficulty:** Intermediate: you train a detector and write a little GStreamer  
**Repository:** https://github.com/SamuelAlexander/dragonwing-shelf-monitor

![Two supermarket shelves, four seconds each. Every product has a thin blue box. The holes between products are framed in amber and the widest is labeled "Checking"; after two seconds the frames turn red and the label reads "Out of stock"](images/hero.gif)

Two photos from the demo clip, with the boxes, gaps and alerts the board logged. A gap is amber while the app waits to see if it stays, and red once the alert has gone out.

A shelf with a hole in it is a sale that cannot happen, and somebody has to walk the aisle to notice. A camera pointed at the shelf can look all day. This guide builds the part in between: from a shelf image to a short list of empty slots, each with its row, its position along the row and its width.

## How this works

There is no "empty shelf" model to download, and the public sets of labeled gaps are small and of unclear origin. Products, on the other hand, are well covered: SKU-110K has 11,743 shelf photos with every product boxed, about 150 per photo. So the detector learns a single class, `product`, and the gaps come from geometry.

![The rule's four steps on a coffee shelf, one after another: 92 products in blue boxes; the same boxes in blue and white by shelf row, 5 rows; 4 spaces at least about a product wide, in aqua; 2 of them kept as empty in red, the other 2 in white corner marks](images/how-it-decides.gif)

1. **Find every product.** YOLOX-s, 640 x 640 input. A SKU-110K shelf photo holds 137 boxes at the median and up to 533 in the test split.
2. **Group them into shelf rows.** Products stand on shelves, so the bottom edges in a row line up even when the products differ in height.
3. **Measure the spaces.** Inside a row, any stretch that no box covers and that is at least 0.8 of its neighbors' width is a candidate gap.
4. **Keep the ones that look empty.** A missed product leaves exactly the same hole in the boxes as a real empty slot. The difference is in the pixels: printed packaging is busy, an empty shelf back is plain. The two spaces rejected above sit behind a hanging strip of small colorful packs.

On the board, IMSDK decodes the video, resizes it and runs the detector on the NPU. Two Python files do the rest:

![How it works: six frames of the shelf clip, drawn with the product boxes the board found, feed the Dragonwing IQ-9075, where each step is a card with where it runs: Decode on the video codec, Resize on the GPU, Detect with YOLOX-s on the NPU and Boxes on the CPU, while a pixel copy runs down the side to shelf.py and alerts.py, tagged as your code, which find the rows, the gaps and the empty-looking ones and raise Out of stock once a gap stays for 2 s; Publish sends each alert over MQTT. On the right, the store staff's alerts as red cards, the first of each shelf photo with its time, row and width](images/how-it-works.png)

## Terms used in this guide

| Term | Meaning |
|---|---|
| **IMSDK** | Qualcomm's Intelligent Multimedia SDK: GStreamer plugins that keep decode, pre-processing, NPU inference and encode on the board's dedicated hardware. |
| **Gap** | A stretch of a shelf row with no product, at least 0.8 of a neighboring product's width. |
| **Facing** | One product position on the shelf front, as a planogram counts it. |
| **Planogram** | The shelf's plan: which product goes in which row and position. Here, a per-row strip of facings and gaps drawn from one image. |
| **w8a8** | 8-bit weights and activations: the quantized model the NPU runs. |
| **SKU-110K** | A dataset of 11,743 supermarket shelf photos with every product boxed (one class). |

## What you need

| Item | Notes |
|---|---|
| Dragonwing IQ-9075 EVK | Ubuntu 24.04, set up with [Qualcomm's guide](https://dragonwingdocs.qualcomm.com/Ubuntu/devices/iq9075-evk/set-up-the-device), and SSH access to it |
| QIM SDK 2.1 container | About 5 GB of free disk on the board. Step 5 installs it |
| A computer | Python 3.11. I used a Mac; on Linux, `make_clip.py` also needs `ffmpeg`. For training, about 6 GB of disk for the dataset copy |
| A CUDA GPU | Only to train your own model. Rented by the hour is enough (Step 2) |
| Qualcomm AI Hub account | Only to compile your own model. Free, at https://app.aihub.qualcomm.com |
| An MQTT broker | Optional, for the alerts: `mosquitto` on the board works |

## Set up

```bash
git clone https://github.com/SamuelAlexander/dragonwing-shelf-monitor
cd dragonwing-shelf-monitor
python3.11 -m venv .venv && source .venv/bin/activate
pip install numpy opencv-python pillow ai-edge-litert
```

These four packages are enough to run the trained model on your computer. Training needs more, and Step 2 installs it. `./verify` runs the unit tests.

## Quick start: run the trained model

Download the model from this repository's release, about 81 MB in three files: the 8-bit model for the NPU, the float model for the computer and the PyTorch checkpoint.

```bash
mkdir -p models && cd models
curl -fL --remote-name-all "https://github.com/SamuelAlexander/dragonwing-shelf-monitor/releases/download/v1.0/{shelf_yolox_s_cloud_float.tflite,shelf_yolox_s_cloud_w8a8.tflite,shelf_yolox_s_cloud.pth,SHA256SUMS}"
shasum -a 256 -c SHA256SUMS
cd ..
```

SKU-110K comes as a single 12.2 GB tarball in shuffled order, so its first seconds already hold test photos, which the model never trained on. Take ten photos and stop:

```bash
curl -sL https://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz \
  | python scripts/fetch_sku110k.py ~/Datasets/sku110k --limit 10
python scripts/detect.py --tflite models/shelf_yolox_s_cloud_float.tflite \
  --names test_2359.jpg test_412.jpg test_2864.jpg --out out/first.json
python scripts/show_gaps.py --det out/first.json --names test_2359.jpg test_412.jpg test_2864.jpg --out out/first
```

```
test_2359.jpg 165 boxes 8 rows 6 kept 3 rejected
test_412.jpg 147 boxes 12 rows 9 kept 4 rejected
test_2864.jpg 162 boxes 11 rows 9 kept 0 rejected
```

![The first picture the quick start writes: a soap shelf with its products boxed in blue and white by row and 6 gaps in red, beside a planogram of its 8 rows](images/quick-start.jpg)

`out/first/` has a picture like this for each photo: rows in blue and white, gaps that look empty in red, rejected spaces in gray, and the planogram beside the photo. The biggest red box here is only half right, because pink bath puffs hang in front of it. The third photo is a fridge, where the rule takes door frames for gaps ([why](#where-the-camera-has-to-be)). For your own photo, give its path to `--names` in both commands.

From here you can go straight to [Step 5](#step-5-run-it-in-imsdk-on-the-board) and run the 8-bit model on the board. Steps 1 to 4 show how I made it, and you need them only to train your own.

The weights are for academic and non-commercial use only, because they were trained on SKU-110K. Its authors allowed me to share them.

## Step 1: get SKU-110K

This time take the whole tarball. `scripts/fetch_sku110k.py` streams it, shrinks every photo to 1280 pixels on its longer side, and rescales the boxes to match, so only about 5 GB ever lands on disk:

```bash
curl -fL https://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz \
  | python scripts/fetch_sku110k.py ~/Datasets/sku110k
```

Five files in the tarball are truncated and are skipped (four train images and one test image). You end with 8,215 training, 588 validation and 2,935 test photos.

## Step 2: train the product detector

Install the training packages and YOLOX, and get YOLOX's COCO checkpoint, the starting point:

```bash
pip install -r requirements.txt
git clone --depth 1 https://github.com/Megvii-BaseDetection/YOLOX.git ../YOLOX
pip install --no-build-isolation --no-deps -e ../YOLOX
mkdir -p ~/Datasets/sku110k/weights
curl -fL -o ~/Datasets/sku110k/weights/yolox_s.pth \
  https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_s.pth
```

Then train, and score the best checkpoint on the test photos:

```bash
python scripts/train.py --data ~/Datasets/sku110k --weights ~/Datasets/sku110k/weights/yolox_s.pth \
  --model yolox-s --size 640 --epochs 40 --batch 32 --out results/train/cloud
python scripts/eval_det.py --data ~/Datasets/sku110k --ckpt results/train/cloud/best.pth \
  --split test --out results/train/cloud/test_eval.json
```

![A toothpaste shelf after one short epoch, with 52 products boxed, then after the full training with 102](images/training.gif)

The same test photo after a single epoch on 400 photos, a trial run on my Mac, and after the full training. The first model misses about half the products, and each one it misses is a hole that could pass for an empty slot.

I trained on a rented RTX 4090: 40 epochs at batch 32, 0.75 s an iteration, about 2.1 hours, after about 30 minutes of streaming the dataset onto the machine. On my M1 Pro, busy with other jobs at the time, the same loop took 4.9 s an iteration at batch 4, far too slow for 40 epochs. `scripts/cloud_train.sh` is the whole cloud job, from installing YOLOX to the test evaluation. Before you give the machine back, copy `results/train/cloud/best.pth` to your computer: Step 4 needs it.

![A line chart of AP50 on the validation photos, scored every five epochs: 0.827 after 5, 0.864 after 25, 0.865 after 40](images/training-curve.png)

Most of the gain is in the first 25 epochs. On the 2,935 test photos, scored COCO-style with up to 300 detections a photo, the best checkpoint gets **AP50 0.895** and AP 0.548 (`results/train/cloud/`). It is the release's `shelf_yolox_s_cloud.pth`, so you can repeat the scoring without training: pass `--ckpt models/shelf_yolox_s_cloud.pth`.

`scripts/train.py` is a plain PyTorch loop around YOLOX's own model and loss, so the same file runs on CUDA, on Apple's MPS and on the CPU. It adds its lines to the logs in `--out`, so give your own run a new folder if you want to keep mine.

Gotcha: YOLOX passes tensor types around as strings (`x.type()` gives `torch.mps.FloatTensor`), which Apple's MPS backend rejects. `scripts/yolox_compat.py` patches the three places that do it.

## Step 3: see what the rule finds

Before any detector is involved, run the gap rule on SKU-110K's own hand-drawn boxes. This shows what the rule does when the boxes are as good as they get:

```bash
python scripts/show_gaps.py --gt --names test_1103.jpg test_1189.jpg test_760.jpg --out out/labels
```

```
test_1103.jpg 189 boxes 8 rows 3 kept 2 rejected
test_1189.jpg 173 boxes 10 rows 10 kept 0 rejected
test_760.jpg 145 boxes 9 rows 2 kept 4 rejected
```

`out/labels/` now has the three photos with their rows, gaps and a planogram strip. The same results, drawn for this guide:

![Three shelf photos from the SKU-110K test split with the labeled products outlined in alternating blue and white per shelf row; red boxes mark the gaps kept and aqua areas with white corner marks the spaces the emptiness check rejected](images/rule-on-labels.jpg)

Each color band is a shelf, except at the top of the right-hand photo, where the upper layer of stacked bags makes a band of its own. Every red box sits on bare shelf. Most aqua areas hold something that nobody labeled, such as the cone-filter sign on the top shelf. At least two are real empty slots that the check threw out: the pegboard slot on the top shelf of the first photo, right of center, and the dark slot beside the New England Coffee in the third, which measured 0.050 against a limit of 0.047.

### How the rows come together

![A soap shelf with 103 labeled products. The shelf rows light up in turn from the top until 6 are drawn, then 12 spaces appear in aqua, and 7 of them stay as red boxes](images/rows.gif)

Each box links to the nearest box on its right whose bottom edge sits at the same height. A box that touches the top of a similar box beneath it is a stacked pack and joins that box's row.

Getting this right took three rounds of checking every row and every gap on 15 random test photos (`results/rows-check/`). The first version treated a bottle on the shelf above as stacked on the bottle below, and on tightly spaced shelves it chained five shelves into a single row. Stacking now needs the two boxes to touch and to be about the same size.

The demo clip then showed three more mistakes: a hanging strip of sachets read as a row, a stack in one bay chained to products in the next, and a shelf split in two because the products on its right stand further back. So a row now has to be wider than three products or shorter than four, and no link crosses more than eight empty product widths.

## Where the camera has to be

The rule assumes a single shelf fixture seen roughly square-on, with products standing on open shelves. Judging by eye, the photos that worked were within about 10 to 15 degrees of square-on. Three kinds of view gave most of the false gaps in the check, and no rule fixes them:

![Four views in turn. Square-on: the rows follow the shelves and the red gaps sit on bare shelf. Down the aisle: the rows break up. Fridge doors: the dark door frames are marked as gaps. Peg-hook wall: there is no shelf line to follow](images/views.gif)

| View | What goes wrong |
|---|---|
| Down the aisle, along the shelves | Shelves converge, so rows break into pieces |
| Glass cooler doors | The door frames between products read as empty slots |
| Peg-hook walls and mixed displays | There is no shelf line for the products to stand on |

On the 12 photos in the check that do meet this, the rule kept 46 gaps: 35 empty, 5 too narrow to call and 6 false. I tuned the rule on these photos, so go by the [blind checks](#what-the-rule-gets-wrong) instead.

## Step 4: compile for the NPU with AI Hub

```bash
qai-hub configure --api_token <your AI Hub token>
python scripts/export_aihub.py --ckpt results/train/cloud/best.pth --name shelf_yolox_s_cloud
```

The script traces the model, box decoding included, and has AI Hub compile a float TFLite and a w8a8 one for the IQ-9075, calibrated on 32 validation photos. Both land in `models/`.

Gotcha: an AI Hub quantize job sat still for almost two hours. The same model went through normally the second time, so if a job doesn't move, submit it again.

Gotcha: keep the outputs apart. YOLOX usually ends in one tensor that holds box coordinates (0 to 640) next to scores (0 to 1). In 8 bits, the coordinates set that tensor's scale and every score rounds to almost nothing. The export writes six outputs instead, boxes and scores for each of the three heads, so each gets its own scale.

Check the 8-bit model on the computer first. `scripts/make_clip.py` turns test photos into a short video and `scripts/clip_frames.py` runs a model over it:

```bash
python scripts/make_clip.py --names $(cat results/npu/test20_names.txt) --seconds 0.2 --fps 10 --zoom 0 \
  --out ~/Datasets/sku110k/clips/test20.mp4
python scripts/clip_frames.py ~/Datasets/sku110k/clips/test20.mp4 results/npu/test20_cloud_mac_cpu_float.jsonl --tflite models/shelf_yolox_s_cloud_float.tflite
python scripts/clip_frames.py ~/Datasets/sku110k/clips/test20.mp4 results/npu/test20_cloud_mac_cpu_w8a8.jsonl --tflite models/shelf_yolox_s_cloud_w8a8.tflite
python scripts/compare_npu.py results/npu/test20_cloud_mac_cpu_float.jsonl results/npu/test20_cloud_mac_cpu_w8a8.jsonl --out results/npu/cloud_mac_cpu_w8a8_vs_float.json
```

On the computer's CPU, the w8a8 model matches 98.8% of the float model's boxes at IoU 0.5. Once the board is set up (Step 5), run the same clip there, copy the result back and compare:

```bash
bash scripts/board_run.sh clips/test20.mp4 results/npu/test20_cloud_npu.jsonl --model models/shelf_yolox_s_cloud_w8a8.tflite   # on the board
python scripts/compare_npu.py results/npu/test20_cloud_mac_cpu_float.jsonl results/npu/test20_cloud_npu.jsonl --out results/npu/cloud_diff.json
```

The NPU matches 98.8% too:

![A mouthwash shelf. The float model finds 105 boxes; the 8-bit model on the NPU finds all 105 again plus 18 extra ones in pink](images/eight-bit.gif)

The 8-bit model errs on the side of more: about 11% of its boxes, in pink, have no partner in the float run. Here most of them sit on the stacked toothpaste packs at the bottom.

## Step 5: run it in IMSDK on the board

`qtimlpostprocess`, IMSDK's usual post-processing element, keeps at most 50 detections a frame, and a shelf photo holds 137 at the median. So the pipeline stops at the inference element and hands the raw output tensors to Python:

```
filesrc ! qtdemux ! queue ! h264parse ! v4l2h264dec ! queue ! tee name=t
  t. ! queue ! qtimlvconverter ! queue ! qtimltflite (NPU) ! queue ! appsink   -> boxes and scores
  t. ! queue ! videoconvert ! videoscale ! video/x-raw,format=BGR,width=960,height=720 ! appsink   -> a copy for the emptiness check
```

`qtimltflite` returns float32 even from the w8a8 model, so Python reads boxes and scores directly. `scripts/shelf_frames.py` builds this pipeline and runs the rest of the rule on each frame.

### Set up the board

On the board, once: install Docker, and `mosquitto` if you want the alerts over MQTT.

```bash
sudo apt update
sudo apt install docker.io curl mosquitto mosquitto-clients
```

Add Qualcomm's device and environment files for the IQ-9075, which tell Docker what the container may use (NPU, GPU, video codec). They come from [Qualcomm's Docker page](https://imsdkdocs.qualcomm.com/advanced/docker). My board runs Ubuntu Desktop; for Ubuntu Server, take the `ubuntu_server` files listed there. The server limits downloads (HTTP 429), so `--retry` keeps trying; if it gives up, run the line again.

```bash
sudo mkdir -p /etc/cdi /etc/docker/env
sudo curl -fL --retry 5 --retry-delay 10 -o /etc/cdi/qimsdk.json "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/cdi/qcs9075_ubuntu_desktop_qimsdk.json?inline=false"
sudo curl -fL --retry 5 --retry-delay 10 -o /etc/docker/env/qimsdk.env "https://git.codelinaro.org/clo/le/sdk-tools/-/raw/fcc71f5f12791f77d8174cb5772eab6c785578d7/qimsdk-debian/env/qcs9075_ubuntu_desktop_qimsdk.env?inline=false"
sudo docker pull artifacts.codelinaro.org/iot-solutions-microservices/qimsdk-python:2.1.0
```

Gotcha: ask for `2.1.0`, the version I tested. `latest` is now 2.2.0, which I haven't tried.

### Run it on a clip

Build the demo clip on the computer (it needs the full dataset; with only the quick start's photos, use `--names test_2359.jpg test_412.jpg` and leave out `--center`), then copy the repo, the clips and the w8a8 model to the board (replace `<board>` with its SSH address):

```bash
python scripts/make_clip.py --names test_1217.jpg test_1666.jpg test_728.jpg test_1753.jpg test_2579.jpg test_1197.jpg \
  --center 0.6 0.45 0.55 0.72 0.7 0.5 --out ~/Datasets/sku110k/clips/shelves6.mp4
rsync -a --exclude .venv ./ <board>:dragonwing-shelf-monitor/
rsync -a ~/Datasets/sku110k/clips/ <board>:dragonwing-shelf-monitor/clips/
```

On the board, in that folder, `scripts/board_run.sh` starts the QIM SDK container with the folder mounted and runs the pipeline on a clip:

```bash
bash scripts/board_run.sh clips/shelves6.mp4 results/npu/shelves6_cloud_npu.jsonl \
  --model models/shelf_yolox_s_cloud_w8a8.tflite --events results/events-cloud --cut-every 120 --mqtt 127.0.0.1:1883
```

![Two gaps from the board's run side by side. The left one is seen in every frame: its bar fills amber, turns red at 2 seconds and an Out of stock alert goes out. The right one flickers, seen in 18 of 120 frames, and ends with No alert](images/hold.gif)

`clips/shelves6.mp4` is the six photos with a slow zoom, a 24-second video. I chose all six from photos where the first audit (below) had confirmed an empty slot, so they show the rule at work and are no random sample. `--cut-every 120` tells the alert timer that the clip jumps to another shelf every 120 frames; leave it out for a camera. `--mqtt` is optional too, and `127.0.0.1` reaches a `mosquitto` on the board itself, because the container shares its network. Each frame becomes a JSON line with its boxes, rows and gaps. `scripts/shelf_frames.py` reads MP4 files only: a live camera needs another source element. I haven't tested one, and Qualcomm's Docker page says the container doesn't support cameras.

A gap that stays on screen for 2 seconds (`--hold`) raises an alert. The space between the two coffee pouches showed up in only 18 of the 120 frames, so it raised nothing. It does look empty, but it is right at the limit of 0.8 product widths, so count it as a miss. A gap that disappears for more than half a second (`--grace`) starts over, so a shopper who stops in front of an empty slot can cause a second alert for it. Each alert is a JSON message on the topic `shelf/out_of_stock`. The snapshot stays on the board, in the `--events` folder, and the message carries its path:

```json
{"event": "out_of_stock", "gap_id": 26, "frame": 420, "t": 14.0, "row": 4, "x_span": [11.0, 14.7], "slots": 2.75, "seen_for_s": 2.0, "box": [772, 702, 1029, 866], "snapshot": "snapshots/gap026_f00420.jpg"}
```

![The snapshot saved for this alert, the coffee shelf with a red box on the empty slot, with the fields of its message beside and below it](images/alert.jpg)

`row` counts from 0 at the top shelf. The GIFs and the diagram count from 1, so `"row": 4` is their row 5. `x_span` is the gap's position along its row, counted in the row's median product width from its left end. `slots` is the gap's width in the width of its two neighbors, so the two can differ.

Gotcha: my first tracker treated a gap as new whenever its row number changed, and the number changes for a whole shelf when the detector finds or loses a row above it. It raised 53 alerts on this clip. Two rows can also report the same space, and the copy started a timer of its own. The tracker now goes by where the gap is in the picture and keeps the copy silent, which leaves 33 alerts.

### Draw the planogram

`detect.py` runs the detector on a photo, and `show_gaps.py` draws each row's facings and empty slots beside it (with only the quick start's photos, use `test_2359.jpg`):

```bash
python scripts/detect.py --tflite models/shelf_yolox_s_cloud_float.tflite --names test_1103.jpg --out out/test_1103.json
python scripts/show_gaps.py --det out/test_1103.json --names test_1103.jpg --out out/detector
```

![A shelf photo beside its planogram, which builds up row by row: gray blocks for the products, red frames where a slot is empty, two in row 6 and two in row 7](images/planogram.gif)

Rows 1 and 2 also have openings without a red frame. The rule found those too, and the emptiness check rejected them because hooks and a security tag show through.

## What the rule gets wrong

Three cases it doesn't report at all, by design. A gap needs a product on both sides, so a shelf that is completely empty stays silent. A stretch wider than eight products splits its row in two and isn't reported. A row with fewer than five products is dropped, gaps included. A real store would need a check of its own for these, such as the number of rows the shelf should have.

Two audits came before the row check above, on the rule's first version. Each took 48 random gaps that the rule found on the test split's hand-drawn boxes and judged each one from a crop: an empty slot, or not. The judge, here and in every other check of rows and gaps in this guide, was an AI model looking at the picture, not a person who knows the store. Read the shares as estimates.

The first audit, with gaps at the ends of rows still switched on, found that the boxes alone are a poor guide:

![A chart of the first audit's verdicts. Of 26 spaces between products, 10 were empty, 11 were not and 5 were unclear. Of 22 at a row end, 2 were empty and 20 were not](images/audit-first.png)

Row ends are mostly the edge of the shelf unit or the photo, so the rule leaves them out. Between products, half of the "gaps" hold something: SKU-110K's labelers skipped some items (hanging packs, shelf talkers, products in shadow), and the rule cannot tell an unlabeled product from an empty slot. A detector that misses a product leaves the same hole, which is why Step 4 of the rule looks at the pixels.

The edge density inside a candidate (the share of pixels a Canny filter marks as edges) separates the two cases well:

![Four candidate gaps, each beside the edges found inside it and a bar with the limit at 0.047. A plain shelf back is kept and tubes that nobody labeled are rejected, both rightly; an empty slot with white dividers is rejected and plain green packs are kept, both wrongly](images/plain-or-busy.gif)

The limit, 0.047, comes from the first audit. The second audit was judged before any edge density was computed for its gaps, so it is a fair test of that limit:

![A chart with a dot for each of the 45 gaps the second audit could judge, by edge density. Under the 0.047 limit are 14 of 20 empty slots, which are kept; so are 4 of the 25 that were not empty](images/audit-edges.png)

| Blind audit, 48 gaps between products | Before the check | After the check |
|---|---|---|
| Judged empty, kept | 20 of 20 | 14 of 20 |
| Judged not empty, kept | 25 of 25 | 4 of 25 |
| Share of kept gaps that are empty | 0.44 | 0.78 |

The judge couldn't call 3 of the 48 crops, so the table counts the other 45.

The check costs 6 of the 20 real gaps in exchange for cutting most of the false ones. The empty slots it drops have something busy showing through: pegboard, the shelf edge below, stock further back. The false ones it keeps are dim or blurred patches and plain, low-contrast packaging. `results/gaps-audit/` has both audits and `scripts/audit_edges.py` rebuilds the numbers.

The most visible miss is the pusher shelf: an empty slot whose spring-loaded rails show reads as busy. On a photo with five candidate gaps on such shelves (test_653), all five are rejected, and at least three of them are empty. Removing long straight lines before measuring did not help, because packaging has long edges too. On a fixed camera the limit is worth tuning on your own shelves: `--empty-thr` on `scripts/shelf_frames.py` and `scripts/clip_frames.py` sets it.

## Results

![Three shelves from the demo clip: stomach medicine with 154 products found and 4 gaps that look empty, skin care with 62 and 2, deodorant with 78 and 8](images/stores.gif)

Three more shelves from the demo clip, with the boxes and gaps the board logged. On the deodorant shelf, the rule rejected three spaces where the white pushers show: they read as busy.

| Detector | Result | How |
|---|---|---|
| SKU-110K test split | AP50 0.895 | float checkpoint `best.pth` on the rented GPU, 2,935 photos, up to 300 detections each |
| w8a8 on the NPU against float on the CPU | 98.8% of boxes matched | 20 test photos, IoU 0.5 |
| Most boxes in one frame | 251 | the same 20 photos on the NPU, no cap in the pipeline |

### Speed on the board

![A race over three seconds: the NPU gets through 274 shelf photos, the CPU 84 with the same 8-bit model and 24 with the float model](images/npu-cpu.gif)

Inference alone on the IQ-9075, CPU governor pinned to `performance`. `scripts/bench.py` does 5 warm-up runs and 50 timed runs; I ran the five set-ups in turn three times, and each row is the middle round:

| Runtime | Mean | p50 | p90 |
|---|---|---|---|
| NPU, w8a8, `htp_performance_mode` 2 (burst) | 10.93 ms | 10.95 ms | 11.07 ms |
| NPU, w8a8, mode 1 (sustained high) | 11.96 ms | 11.96 ms | 12.13 ms |
| NPU, w8a8, mode not set (the delegate's default) | 17.42 ms | 17.41 ms | 17.79 ms |
| CPU, 8 threads, float | 121.84 ms | 120.80 ms | 125.46 ms |
| CPU, 8 threads, w8a8 | 35.50 ms | 35.27 ms | 36.18 ms |

The whole pipeline on the demo clip, NPU at the delegate's default mode, CPU governor pinned here too:

| What | Result | How |
|---|---|---|
| End to end | 55.2 FPS | 720 frames, 1440 x 1080 H.264 |
| Python's mean time a frame | 10.0 ms | box decoding, rows, gaps, emptiness check, alerts |
| Alerts | 33 alerts, one for each gap that stayed | `--hold 2 --cut-every 120`; all 33 reached the MQTT broker on the board |

The NPU's 17.42 ms sets the pace here; the Python part runs beside it and finishes earlier. `results/bench/README.md` has the details. The inference rows come from `scripts/board_cloud_slot.sh`; after a fix to the alert timer I repeated the end-to-end runs by hand, governor pinned again. That script is for my own set-up: to use it, set `BOARD` and `BOARD_DIR`, and give the board a Python environment in `venv/` with the QNN delegate, both clips and `clips/test_1217.jpg`.

### How good are the gaps?

I scored the trained detector's gaps in two ways, and neither is flattering.

Against the dataset's labels, the same rule runs on SKU-110K's hand-drawn boxes and on the detector's boxes, and the two sets of gaps are compared (2,935 test photos, IoU 0.3):

| Gaps compared | Recall | Precision |
|---|---|---|
| Every candidate space | 0.56 | 0.62 |
| After the emptiness check | 0.65 | 0.66 |

![Two bars, recall 0.65 and precision 0.66, both short of a line at 0.80, the recall I had aimed for](images/gap-scores.png)

I had aimed for a recall of 0.80, so this misses it. Part of the miss is the reference itself, because hand-drawn boxes can be narrower than the product. On a photo of a toothbrush wall (test_2501), the rule finds 67 spaces between the labels, 65 of them filled with packaging, and only 13 between the detector's boxes. I haven't counted how common that is. The detector's confidence threshold isn't the way out either: between 0.2 and 0.5, recall stayed at 0.52 to 0.55 while precision peaked at 0.60 and fell to 0.53. That sweep used an earlier version of the row rule and no emptiness check.

So I also had 48 reported gaps, from 400 random test photos, judged from their crops. Two AI raters worked separately:

| Rater | Empty | Not empty | Can't tell | Share empty |
|---|---|---|---|---|
| First | 26 | 17 | 5 | 0.60 |
| Second | 27 | 18 | 3 | 0.60 |

About 6 in 10 reported gaps are empty slots. In the first rater's 17 false ones, 8 are fridge-door frames, pillars or cooler glass: smooth, dark and vertical, so they pass for an empty shelf back.

![Five crops. Top row, reported but not empty: a pillar, a fridge-door frame and dark packaging, each in a red box. Bottom row, empty but not reported: a pusher slot with its divider showing and an empty cardboard tray, each in a lime box](images/failure-types.jpg)

These are random photos from many stores, taken by hand and often at an angle. On a fixed camera you could mask the door frames and pillars once; I haven't measured how much that helps, because this project has no footage from a fixed camera.

I didn't score the gaps against an independent set of hand-drawn empty-space labels: the public sets are small and their origin is unclear.

## Credits

- SKU-110K: Goldman et al., "Precise Detection in Densely Packed Scenes", CVPR 2019, https://arxiv.org/abs/1904.00853. The dataset at https://github.com/eg4000/SKU110K_CVPR19 is "solely for academic and non-commercial purposes" (read 2026-12-24). Every shelf photo in this guide comes from it, shown with my boxes and marks, with the authors' permission for this guide (Roei Herzig, December 2026). That permission doesn't extend to your own use: ask them.
- YOLOX: Megvii, https://github.com/Megvii-BaseDetection/YOLOX (Apache-2.0).
- Montserrat font: SIL Open Font License, `fonts/OFL.txt`.

## License

The code in this repository is Apache-2.0. The dataset, any image derived from it and the trained weights in the release keep SKU-110K's terms: academic and non-commercial use only, with credit to Goldman et al. The authors allowed me to share the weights (Roei Herzig, December 2026).
