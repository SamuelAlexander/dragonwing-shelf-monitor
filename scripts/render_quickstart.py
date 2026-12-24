"""The quick start's first picture for the README: what show_gaps.py wrote, scaled, with the
author's corner mark (scripts/look.py needs his brand files; no step of the guide does).

    python scripts/render_quickstart.py out/first/test_2359.jpg images/quick-start.jpg
"""
import os
import sys

from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from look import T  # noqa: E402

img = Image.open(sys.argv[1]).convert("RGB")
img = img.resize((1600, round(img.height * 1600 / img.width)), Image.LANCZOS)
T.paste_mark(img, img.width - 8, img.height - 6, side="r", frac=0.03)
img.save(sys.argv[2], quality=86)
print("wrote", sys.argv[2], img.size)
