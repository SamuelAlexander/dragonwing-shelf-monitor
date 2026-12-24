"""Stream SKU-110K from its S3 tarball, downscale every image to a max side of 1280 px,
and rescale the CSV boxes to match. Nothing but the small copies touches the disk.

    curl -s https://trax-geometry.s3.amazonaws.com/cvpr_challenge/SKU110K_fixed.tar.gz \
      | python scripts/fetch_sku110k.py ~/Datasets/sku110k [--limit 10]

--limit N stops after N photos: the tarball is shuffled, so the first few seconds already hold
test photos. The boxes come at its end, so a limited run writes none.
"""
import argparse, csv, io, os, sys, tarfile
from PIL import Image, ImageOps

MAX_SIDE = 1280
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("out")
ap.add_argument("--limit", type=int, default=0, help="stop after this many photos (0: all)")
a = ap.parse_args()
out = os.path.expanduser(a.out)
os.makedirs(f"{out}/images", exist_ok=True)
scales = {}   # image name -> (scale, new_w, new_h)
csvs = {}
n = 0
with tarfile.open(fileobj=sys.stdin.buffer, mode="r|gz") as tar:
    for m in tar:
        if not m.isfile():
            continue
        name = os.path.basename(m.name)
        data = tar.extractfile(m).read()
        if name.endswith(".csv"):
            csvs[name] = data.decode()
            continue
        if not name.lower().endswith(".jpg"):
            continue
        try:
            im = Image.open(io.BytesIO(data))
            im = ImageOps.exif_transpose(im) if False else im  # SKU-110K boxes refer to stored pixels
            im = im.convert("RGB")
        except Exception as e:  # a few SKU-110K files are truncated
            print("skip", name, e, file=sys.stderr)
            continue
        w, h = im.size
        s = min(1.0, MAX_SIDE / max(w, h))
        if s < 1.0:
            im = im.resize((round(w * s), round(h * s)), Image.LANCZOS)
        im.save(f"{out}/images/{name}", quality=92)
        scales[name] = (s, im.size[0], im.size[1], w, h)
        n += 1
        if n % 500 == 0:
            print(n, "images", file=sys.stderr, flush=True)
        if n == a.limit:
            break

if csvs:
    os.makedirs(f"{out}/annotations", exist_ok=True)
for cname, text in csvs.items():
    rows = list(csv.reader(io.StringIO(text)))
    with open(f"{out}/annotations/{cname}", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["image", "x1", "y1", "x2", "y2", "class", "width", "height", "orig_width", "orig_height"])
        for r in rows:
            if len(r) < 8 or r[0] not in scales:
                continue
            s, nw, nh, ow, oh = scales[r[0]]
            x1, y1, x2, y2 = (float(v) * s for v in r[1:5])
            wr.writerow([r[0], f"{x1:.1f}", f"{y1:.1f}", f"{x2:.1f}", f"{y2:.1f}", r[5], nw, nh, ow, oh])
print("done", n, "images,", len(csvs), "csv files", file=sys.stderr)
