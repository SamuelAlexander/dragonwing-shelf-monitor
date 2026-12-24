"""The README's how-it-works diagram (from the author's brand templates, diagram.html and
diagram-phone.html), from the project's own data: six frames of the demo clip as the input,
with the boxes the board found on them, the pipeline on the board as one card per step, and the first out-of-stock alert of each
photo as the store's alert cards, from the board run's own events
(results/events-cloud/events.jsonl: its time, row, width and box).

    python scripts/render_diagram.py --clip ~/Datasets/sku110k/clips/shelves6.mp4

Writes images/how-it-works.png (1600 x 1200, README and Hackster) and
images/how-it-works-phone.png (1080 x 1350, read on a phone), their sources in images/src/
(how-it-works.html, how-it-works-phone.html) and assets (images/src/assets/), shoots them
with the studio's shoot.mjs (Chrome) and puts the corner mark on each.

States, by colour and word: an alert that reached the store staff is a solid red card
("Out of stock"); normal flow is azure. A kept gap is red from the frame it is kept, as on
the footage (the 2 s hold has no colour of its own).
"""
import argparse
import html
import json
import os
import subprocess
import sys

import cv2
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402
from look import F, T  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "images", "src")


def frame_at(cap, i):
    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
    ok, f = cap.read()
    assert ok, i
    return LK.pil(f)


def alert_crop(img, box, w, h):
    """A crop round the gap, the gap in its alert box (fine), at 2 x (w x h)."""
    x1, y1, x2, y2 = box
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    s = max((x2 - x1) / w, (y2 - y1) / h) * 2.2
    cw, ch = w * s, h * s
    x0 = min(max(0, cx - cw / 2), img.width - cw)
    y0 = min(max(0, cy - ch / 2), img.height - ch)
    k = w / cw
    crop = img.crop((round(x0), round(y0), round(x0 + cw), round(y0 + ch))).resize((w * 2, h * 2), Image.LANCZOS)
    o = F.Overlay(crop, s=w * 2 / 1600 * 4)
    o.box(LK.xywh([(x1 - x0) * k * 2, (y1 - y0) * k * 2, (x2 - x0) * k * 2, (y2 - y0) * k * 2]), F.ALERT)
    return o.render()


def mss(t):
    return f"{int(t // 60)}:{int(t % 60):02d}"


def esc(s):
    return html.escape(str(s))


def fill(page, **kw):
    for k, v in kw.items():
        page = page.replace("%%" + k + "%%", str(v))
    assert "%%" not in page, page[page.index("%%"):page.index("%%") + 40]
    return page


def shoot(pages, studio):
    shots = os.path.join(SRC, "shots.json")
    json.dump([{"url": "file://" + src, "out": raw, "w": w, "h": h} for src, raw, _, w, h in pages], open(shots, "w"))
    subprocess.run([os.environ.get("NODE", "/opt/homebrew/bin/node"),
                    os.path.join(studio, "brand", "tools", "shoot.mjs"), shots], check=True)
    os.remove(shots)
    for _, raw, out, _, _ in pages:
        img = Image.open(raw).convert("RGB")
        T.paste_mark(img, img.width - 64, img.height - 64, "r")
        img.save(out)
        os.remove(raw)
        print("wrote", os.path.relpath(out, ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--clip", default=os.path.expanduser("~/Datasets/sku110k/clips/shelves6.mp4"))
    ap.add_argument("--events", default="results/events-cloud/events.jsonl")
    ap.add_argument("--frames", default="results/npu/shelves6_cloud_npu.jsonl", help="the board's log: its boxes go on the input photos")
    ap.add_argument("--summary", default="results/npu/shelves6_cloud_npu_summary.json")
    ap.add_argument("--seg", type=int, default=120, help="clip frames a photo")
    ap.add_argument("--hold", type=float, default=2.0, help="the run's --hold, seconds")
    ap.add_argument("--out", default="images/how-it-works.png")
    ap.add_argument("--phone", default="images/how-it-works-phone.png")
    a = ap.parse_args()
    studio = LK.STUDIO
    assets = os.path.join(SRC, "assets")
    os.makedirs(assets, exist_ok=True)
    for size in ((1600, 1200), (1080, 1350)):
        T.ground(size, "low", seed=LK.SEED).save(os.path.join(assets, f"ground-low-{size[0]}x{size[1]}.png"))
    Image.open(os.path.join(studio, "brand", "templates", "assets", "iq9075_evk_quiet.png")).save(
        os.path.join(assets, "iq9075_evk_quiet.png"))
    summ = json.load(open(a.summary))
    assert os.path.basename(summ["argv"][summ["argv"].index("--events") + 1]) == os.path.basename(os.path.dirname(a.events))
    cap = cv2.VideoCapture(a.clip)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) // a.seg
    first = {}
    for e in map(json.loads, open(a.events)):
        first.setdefault(e["frame"] // a.seg, e)
    recs = {r["frame"]: r for r in map(json.loads, open(a.frames))}
    alerts = []
    for p in range(n):
        i = p * a.seg + a.seg // 2
        f = frame_at(cap, i)
        small = f.resize((640, 480), Image.LANCZOS)
        o = F.Overlay(small, s=0.7)
        LK.products(o, [[v * 640 / f.width for v in b[:4]] for b in recs[i]["boxes"]])
        o.render().resize((320, 240), Image.LANCZOS).save(os.path.join(assets, f"shelf{p + 1}.jpg"), quality=90)
        e = first[p]
        alert_crop(frame_at(cap, e["frame"]), e["box"], 124, 96).save(os.path.join(assets, f"alert{p + 1}.jpg"), quality=92)
        alerts.append((f"alert{p + 1}.jpg", mss(e["t"]), e["row"] + 1, e["slots"]))
    W, H = summ["size"]
    hold = f"{a.hold:g} s"
    fonts = os.path.relpath(os.path.join(ROOT, "fonts"), SRC)

    # full: cameras in a column, the board's steps one card each, the store's alerts as cards
    top, step = 308, 128
    photos = "\n".join(f'  <img class="photo" id="cam{i + 1}" src="assets/shelf{i + 1}.jpg" alt="" '
                       f'style="left:80px; top:{top + i * step}px; width:152px; height:114px">' for i in range(n))
    gap = (top + (n - 1) * step + 114 - top - n * 102) / (n - 1)
    cards = "\n".join(f'  <div class="card alert desk" id="a{i + 1}" style="left:1112px; top:{round(top + i * (102 + gap))}px; width:408px">'
                      f'<img src="assets/{img}" alt=""><div class="name">Out of stock</div>'
                      f'<div class="what">row {row}, {slots:.1f} slots wide</div><div class="t">{t}</div></div>'
                      for i, (img, t, row, slots) in enumerate(alerts))
    zone_h = n * step - step + 114 + 16 + 96
    full = fill(PAGE, fonts=fonts, W=W, H=H, photos=photos, alerts=cards, zone_h=zone_h, hold=esc(hold), n=n,
                last=top + (n - 1) * step + 57)
    # phone: the photos in a row across the top, fewer and wider cards, the alerts beside them
    photos = "\n".join(f'  <img class="photo" src="assets/shelf{i + 1}.jpg" alt="" '
                       f'style="left:{80 + i * 156}px; top:284px; width:140px; height:105px">' for i in range(n))
    cards = "\n".join(f'  <div class="card alert desk" id="a{i + 1}" style="left:612px; top:{528 + i * 116}px; width:388px">'
                      f'<img src="assets/{img}" alt=""><div class="t">{t}</div><div class="name">Out of stock</div>'
                      f'<div class="what">row {row}, {slots:.1f} slots</div></div>'
                      for i, (img, t, row, slots) in enumerate(alerts))
    phone = fill(PHONE, fonts=fonts, photos=photos, alerts=cards, hold=esc(hold), n=n,
                 desk_h=96 + n * 116 - 10 + 16)
    pages = []
    for name, page, out, w, h in (("how-it-works", full, a.out, 1600, 1200),
                                  ("how-it-works-phone", phone, a.phone, 1080, 1350)):
        src = os.path.join(SRC, name + ".html")
        open(src, "w").write(page)
        pages.append((src, os.path.join(SRC, name + "-raw.png"), os.path.join(ROOT, out), w, h))
    shoot(pages, studio)


HEAD = """<!doctype html>
<!-- Brand v4 round 5 diagram (studio brand/templates/%%template%%), written by
     scripts/render_diagram.py from the clip and the board run's events: edit the script, not
     this file. -->
<html lang="en"><head><meta charset="utf-8"><title>How it works</title>
<style>
  @font-face { font-family: "Montserrat"; src: url("%%fonts%%/Montserrat-SemiBold.ttf"); font-weight: 600; }
  @font-face { font-family: "Montserrat"; src: url("%%fonts%%/Montserrat-Bold.ttf"); font-weight: 700; }
  @font-face { font-family: "Montserrat"; src: url("%%fonts%%/Montserrat-ExtraBold.ttf"); font-weight: 800; }
  :root {
    --bg: #0D1715; --text: #F2F4EE; --text-2: #ACBEB9; --line: #314A45; --haze: #6F908A;
    --card: #1D332E; --zone: rgba(13, 23, 21, .42); --accent: #EC8A46;
    --alert: #F0343A; --alert-fill: #B21820; --warn: #FACA34; --ok: #4ED68C; --info: #1E9EFF;
    --warn-tint: rgba(250, 202, 52, .14); --ok-tint: rgba(78, 214, 140, .12); --info-tint: rgba(30, 158, 255, .12);
    --ground: url(assets/ground-low-%%gw%%x%%gh%%.png);
    --font: "Montserrat", "Helvetica Neue", Arial, sans-serif;
  }
  html, body { margin: 0; background: var(--bg); }
  .frame { position: relative; width: %%gw%%px; height: %%gh%%px; background: var(--bg) var(--ground) 0 0 / %%gw%%px %%gh%%px no-repeat;
           overflow: hidden; color: var(--text); font-family: var(--font); font-weight: 600; font-kerning: normal; }
  .key { color: var(--accent); }
  .zone { position: absolute; box-sizing: border-box; border: 2px solid var(--line); background: var(--zone); }
  .card { position: absolute; box-sizing: border-box; background: var(--card); border: 2px solid var(--line); }
  .card.mine { border-color: var(--accent); }
  .card.mine .name { color: var(--accent); }
  .rule .warn { color: var(--warn); } .rule .alert { color: var(--alert); } .rule .ok { color: var(--ok); }
  .rule .to { color: var(--text-2); }
  .card.alert { background: var(--alert-fill); border-color: var(--alert); }
  .card.alert .what { color: var(--text); }
  .photo { position: absolute; box-sizing: border-box; object-fit: cover; outline: 1px solid var(--line); outline-offset: -1px; }
  .desk img { position: absolute; left: 6px; top: 6px; object-fit: cover; }
  .desk .t { position: absolute; font-weight: 800; line-height: 1.1; font-feature-settings: "pnum" 1, "lnum" 1, "tnum" 0; }
  .evk { position: absolute; opacity: .9; }
  svg.wires { position: absolute; inset: 0; width: %%gw%%px; height: %%gh%%px; pointer-events: none; overflow: visible; }
"""

WIRE = """
// Arrows from the boxes of the elements they join (the template's wire(): "id:side[:dx,dy]",
// kind flow (azure) or alert (red); opts.via the elbow, opts.head false, opts.pts explicit).
const svg = document.querySelector("svg.wires"), NS = "http://www.w3.org/2000/svg";
const COL = { flow: "#1E9EFF", alert: "#F0343A", key: "#EC8A46", quiet: "#6F908A" };
const frame = document.querySelector(".frame").getBoundingClientRect();
function pt(spec) {
  const [id, side, off] = spec.split(":"), b = document.getElementById(id).getBoundingClientRect();
  const [dx, dy] = off ? off.split(",").map(Number) : [0, 0];
  const x = { l: b.left, r: b.right, t: (b.left + b.right) / 2, b: (b.left + b.right) / 2 }[side] - frame.left;
  const y = { t: b.top, b: b.bottom, l: (b.top + b.bottom) / 2, r: (b.top + b.bottom) / 2 }[side] - frame.top;
  return [x + dx, y + dy, side];
}
function wire(from, to, kind = "flow", o = {}) {
  const w = W_, c = COL[kind], gap = 3, head = HEAD_;
  let pts = o.pts;
  if (!pts) {
    const [x1, y1, s1] = pt(from), [x2, y2, s2] = pt(to);
    if ((s1 === "r" || s1 === "l") && (s2 === "r" || s2 === "l")) {
      const v = o.via ?? (x1 + x2) / 2;
      pts = y1 === y2 ? [[x1, y1], [x2, y2]] : [[x1, y1], [v, y1], [v, y2], [x2, y2]];
    } else if ((s1 === "t" || s1 === "b") && (s2 === "t" || s2 === "b")) {
      const v = o.via ?? (y1 + y2) / 2;
      pts = x1 === x2 ? [[x1, y1], [x2, y2]] : [[x1, y1], [x1, v], [x2, v], [x2, y2]];
    } else if (s1 === "r" || s1 === "l") pts = [[x1, y1], [x2, y1], [x2, y2]];
    else pts = [[x1, y1], [x1, y2], [x2, y2]];
  }
  const n = pts.length, [ax, ay] = pts[n - 2], [bx, by] = pts[n - 1];
  const len = Math.hypot(bx - ax, by - ay) || 1, ux = (bx - ax) / len, uy = (by - ay) / len;
  const tip = [bx - ux * gap, by - uy * gap], base = [tip[0] - ux * head, tip[1] - uy * head];
  const line = pts.slice(0, n - 1).concat([o.head === false ? [bx, by] : base]);
  const p = document.createElementNS(NS, "path");
  p.setAttribute("d", "M" + line.map((q) => q.join(" ")).join(" L"));
  p.setAttribute("fill", "none"); p.setAttribute("stroke", c); p.setAttribute("stroke-width", w);
  svg.appendChild(p);
  if (o.head !== false) {
    const h = document.createElementNS(NS, "path"), px = -uy * head * .55, py = ux * head * .55;
    h.setAttribute("d", `M${tip[0]} ${tip[1]} L${base[0] + px} ${base[1] + py} L${base[0] - px} ${base[1] - py} Z`);
    h.setAttribute("fill", c);
    svg.appendChild(h);
  }
}
const down = (a, b, x, kind = "flow") => wire(null, null, kind, { pts: [[x, pt(a + ":b")[1]], [x, pt(b + ":t")[1]]] });
"""

PAGE = (HEAD.replace("%%template%%", "diagram.html").replace("%%gw%%", "1600").replace("%%gh%%", "1200") + """
  h1 { position: absolute; left: 61px; top: 46px; margin: 0; font-weight: 800; font-size: 68px; letter-spacing: -.012em; line-height: 1.1; }
  .lede { position: absolute; left: 64px; top: 130px; margin: 0; font-size: 26px; color: var(--text-2); }
  .zone > h2 { position: absolute; left: 18px; top: 14px; margin: 0; font-weight: 700; font-size: 28px; line-height: 1.15; white-space: nowrap; }
  .zone > p { position: absolute; left: 18px; top: 52px; margin: 0; font-size: 19px; color: var(--text-2); white-space: nowrap; }
  .card { height: 74px; }
  .card .name { position: absolute; left: 18px; top: 9px; font-weight: 700; font-size: 28px; line-height: 1.15; white-space: nowrap; }
  .card .what { position: absolute; left: 18px; top: 42px; font-size: 19px; line-height: 1.15; color: var(--text-2); white-space: nowrap; }
  .card .chip { position: absolute; right: 14px; top: 13px; padding: 5px 9px 4px; background: var(--line); font-size: 14px; line-height: 1;
                letter-spacing: .12em; text-transform: uppercase; color: var(--text); }
  .card .tag { position: absolute; left: 14px; top: -11px; padding: 0 6px; background: var(--card); font-size: 14px; line-height: 20px;
               letter-spacing: .12em; text-transform: uppercase; color: var(--accent); }
  .card .rule { position: absolute; left: 18px; top: 80px; font-weight: 700; font-size: 22px; line-height: 1.15; white-space: nowrap; }
  .rule .to { padding: 0 10px; }
  .desk { height: 102px; }
  .desk img { width: 104px; height: 86px; }
  .desk .name { left: 124px; top: 14px; font-size: 24px; }
  .desk .what { left: 124px; top: 54px; font-size: 19px; }
  .desk .t { right: 16px; top: 9px; font-size: 36px; }
  .rail { position: absolute; writing-mode: vertical-rl; transform: rotate(180deg); font-size: 14px; line-height: 1;
          letter-spacing: .14em; text-transform: uppercase; color: var(--info); }
  .evk { left: 964px; top: 222px; height: 58px; }
</style>
</head>
<body><div class="frame">
  <h1>Find the <span class="key">empty slots</span></h1>
  <p class="lede">How the pipeline runs on the Dragonwing IQ-9075</p>

  <!-- input: the demo clip's six shelf photos -->
  <div class="zone" style="left:64px; top:212px; width:184px; height:%%zone_h%%px"><h2>Camera</h2><p>%%W%% x %%H%%</p></div>
%%photos%%

  <!-- the board: the detector's branch indented beside the rail that carries the pixel copy
       to the empty check -->
  <div class="zone" style="left:284px; top:212px; width:776px; height:%%zone_h%%px"><h2>Dragonwing IQ-9075</h2><p>Qualcomm IMSDK, then Python</p></div>
  <img class="evk" src="assets/iq9075_evk_quiet.png" alt="">
  <div class="card" id="decode" style="left:330px; top:308px; width:706px"><div class="name">Decode</div><div class="what">v4l2h264dec, H.264 to frames</div><span class="chip">Codec</span></div>
  <div class="card" id="resize" style="left:378px; top:432px; width:658px"><div class="name">Resize</div><div class="what">qtimlvconverter, to the model's 640 x 640 input</div><span class="chip">GPU</span></div>
  <div class="card" id="detect" style="left:378px; top:556px; width:658px"><div class="name">Detect</div><div class="what">qtimltflite, YOLOX-s finds every product</div><span class="chip">NPU</span></div>
  <div class="card" id="boxes" style="left:378px; top:680px; width:658px"><div class="name">Boxes</div><div class="what">raw output tensors to boxes, in Python</div><span class="chip">CPU</span></div>
  <div class="card mine" id="mine" style="left:330px; top:804px; width:706px; height:120px"><span class="tag" style="left:40px">Your code</span>
    <div class="name">shelf.py, alerts.py</div><div class="what">shelf rows, gaps about a product wide, the empty check</div><span class="chip">CPU</span>
    <div class="rule"><span style="color:var(--text)">Empty-looking gap, seen for %%hold%%</span><span class="to">then</span><span class="alert">Out of stock</span></div></div>
  <div class="card" id="publish" style="left:330px; top:974px; width:706px"><div class="name">Publish</div><div class="what">a message per alert over MQTT, a snapshot on disk</div><span class="chip">CPU</span></div>
  <div class="rail" style="left:360px; top:540px">pixel copy</div>

  <!-- output: the first alert of each photo, as the store staff get it -->
  <div class="zone" style="left:1096px; top:212px; width:440px; height:%%zone_h%%px"><h2>Store staff</h2><p>an MQTT alert per empty slot</p></div>
%%alerts%%

  <svg class="wires" viewBox="0 0 1600 1200"></svg>
</div>
<script>
""" + WIRE.replace("W_", "3").replace("HEAD_", "12") + """
// the photos: a stub from each frame into one collector, up to the decoder
for (let i = 1; i <= %%n%%; i++) wire(`cam${i}:r`, `cam${i}:r:18,0`, "flow", { head: false });
wire(null, null, "flow", { pts: [[250, %%last%%], [266, %%last%%], [266, pt("decode:l")[1]], [330, pt("decode:l")[1]]] });
// the detector's path down the cards, the pixel copy down the rail to the empty check
const steps = ["decode", "resize", "detect", "boxes", "mine", "publish"];
for (let i = 0; i + 1 < steps.length; i++) down(steps[i], steps[i + 1], 760);
down("decode", "mine", 354);
// alerts go to the store staff in red
wire("publish:r", "a1:l", "alert", { via: 1074 });
</script>
</body></html>
""")

PHONE = (HEAD.replace("%%template%%", "diagram-phone.html").replace("%%gw%%", "1080").replace("%%gh%%", "1350") + """
  h1 { position: absolute; left: 61px; top: 56px; margin: 0; font-weight: 800; font-size: 74px; letter-spacing: -.012em; line-height: 1.1; }
  .lede { position: absolute; left: 64px; top: 150px; margin: 0; font-size: 30px; color: var(--text-2); }
  .zone > h2 { position: absolute; left: 18px; top: 14px; margin: 0; font-weight: 700; font-size: 34px; line-height: 1.15; white-space: nowrap; }
  .zone > p { position: absolute; left: 18px; top: 58px; margin: 0; font-size: 25px; color: var(--text-2); white-space: nowrap; }
  .card { height: 80px; }
  .card .name { position: absolute; left: 16px; top: 4px; font-weight: 700; font-size: 38px; line-height: 1.15; white-space: nowrap; }
  .card .what { position: absolute; left: 16px; top: 47px; font-size: 25px; line-height: 1.1; color: var(--text-2); white-space: nowrap; }
  .card .chip { position: absolute; right: 12px; top: 14px; padding: 6px 9px 5px; background: var(--line); font-size: 19px; line-height: 1;
                letter-spacing: .1em; text-transform: uppercase; color: var(--text); }
  .card.mine .name { top: 12px; }
  .card.mine .what { top: 56px; }
  .card .tag { position: absolute; left: 12px; top: -14px; padding: 0 6px; background: var(--card); font-size: 19px; line-height: 26px;
               letter-spacing: .1em; text-transform: uppercase; color: var(--accent); }
  .card .rule { position: absolute; left: 16px; top: 98px; font-weight: 700; font-size: 27px; line-height: 1.15; white-space: nowrap; }
  .rule .to { padding: 0 8px; }
  .desk { height: 106px; }
  .desk img { width: 124px; height: 90px; }
  .desk .t { left: 142px; top: -2px; font-size: 42px; }
  .desk .name { left: 142px; top: 42px; font-size: 27px; }
  .desk .what { left: 142px; top: 74px; font-size: 22px; }
  .evk { right: 532px; top: 446px; height: 50px; }
</style>
</head>
<body><div class="frame">
  <h1>Find the <span class="key">empty slots</span></h1>
  <p class="lede">How it runs on the Dragonwing IQ-9075</p>

  <div class="zone" style="left:64px; top:222px; width:952px; height:185px"><h2>Shelf camera</h2></div>
%%photos%%

  <div class="zone" style="left:64px; top:432px; width:500px; height:%%desk_h%%px"><h2>On the board</h2><p>IMSDK, then Python</p></div>
  <img class="evk" src="assets/iq9075_evk_quiet.png" alt="">
  <div class="card" id="decode" style="left:82px; top:528px; width:464px"><div class="name">Decode</div><div class="what">H.264 to frames</div><span class="chip">Codec</span></div>
  <div class="card" id="detect" style="left:82px; top:662px; width:464px"><div class="name">Detect</div><div class="what">YOLOX-s: every product</div><span class="chip">NPU</span></div>
  <div class="card" id="boxes" style="left:82px; top:796px; width:464px"><div class="name">Boxes</div><div class="what">tensors to boxes</div><span class="chip">CPU</span></div>
  <div class="card mine" id="mine" style="left:82px; top:930px; width:464px; height:150px"><span class="tag">Your code</span>
    <div class="name">shelf.py</div><div class="what">rows, gaps, empty check</div><span class="chip">CPU</span>
    <div class="rule"><span style="color:var(--text)">Empty %%hold%%</span><span class="to">then</span><span class="alert">Out of stock</span></div></div>
  <div class="card" id="publish" style="left:82px; top:1134px; width:464px"><div class="name">Publish</div><div class="what">over MQTT, snapshot on disk</div><span class="chip">CPU</span></div>

  <div class="zone" style="left:596px; top:432px; width:420px; height:%%desk_h%%px"><h2>Store staff</h2><p>an alert per empty slot</p></div>
%%alerts%%

  <svg class="wires" viewBox="0 0 1080 1350"></svg>
</div>
<script>
""" + WIRE.replace("W_", "4").replace("HEAD_", "15") + """
// the photos into the decoder
wire(null, null, "flow", { pts: [[400, 407], [400, 528]] });
const steps = ["decode", "detect", "boxes", "mine", "publish"];
for (let i = 0; i + 1 < steps.length; i++) down(steps[i], steps[i + 1], 314);
wire("publish:r", "a1:l", "alert", { via: 580 });
</script>
</body></html>
""")

if __name__ == "__main__":
    main()
