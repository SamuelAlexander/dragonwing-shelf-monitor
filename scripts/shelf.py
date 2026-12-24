"""Shelf geometry: group product boxes into shelf rows and find the gaps between them.

Products stand on shelves, so the bottom edges of the boxes in one row line up even when
the products differ in height. A row is a chain of boxes, each linked to the nearest box
to its right whose bottom edge sits at the same height (after removing the photo's tilt).
A gap is a space in a chain wide enough to hold a product of the neighbours' width.

Boxes are numpy arrays of shape (N, 4) in pixels: x1, y1, x2, y2.
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Row:
    idx: np.ndarray            # indices into the box array, left to right
    gaps: list = field(default_factory=list)   # list of Gap

    def __len__(self):
        return len(self.idx)


@dataclass
class Gap:
    x1: float
    y1: float
    x2: float
    y2: float
    row: int                   # row number, 0 = top shelf
    slots: float               # gap width in product widths
    kind: str = "between"      # "between" two products, or "end" of a row

    @property
    def box(self):
        return np.array([self.x1, self.y1, self.x2, self.y2])


def med(v):
    """np.median for a short 1-D array, without its overhead (the rule takes hundreds a frame)."""
    s, k = np.sort(v), len(v) // 2
    return s[k] if len(s) % 2 else (s[k - 1] + s[k]) / 2


def estimate_tilt(boxes):
    """Median slope of bottom edges between horizontally adjacent, overlapping boxes."""
    if len(boxes) < 3:
        return 0.0
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    bot = boxes[:, 3]
    h = boxes[:, 3] - boxes[:, 1]
    # close[a, b]: b starts right of a (up to 0.3 of a's width inside it) with its bottom near a's
    close = ((boxes[None, :, 0] >= (boxes[:, 2] - 0.3 * (boxes[:, 2] - boxes[:, 0]))[:, None]) & (cx[None] > cx[:, None])
             & (np.abs(bot[None] - bot[:, None]) < 0.25 * np.minimum(h[None], h[:, None])))
    a = np.where(close.any(1))[0]
    b = np.argmin(np.where(close[a], boxes[None, :, 0], np.inf), axis=1)
    return float(med((bot[b] - bot[a]) / (cx[b] - cx[a]))) if len(a) else 0.0


def find_rows(boxes, tol=0.35):
    """Chain boxes into rows. Returns rows sorted top to bottom and the tilt used."""
    n = len(boxes)
    if n == 0:
        return [], 0.0
    tilt = estimate_tilt(boxes)
    cx = (boxes[:, 0] + boxes[:, 2]) / 2
    bot = boxes[:, 3] - tilt * cx            # bottoms with the tilt removed
    h = boxes[:, 3] - boxes[:, 1]
    # link[a, b]: b starts to the right of a's center with its bottom at the same height
    link = ((boxes[None, :, 0] > cx[:, None]) & (np.abs(bot[None] - bot[:, None]) < tol * np.minimum(h[None], h[:, None]))
            & linkable(boxes))
    np.fill_diagonal(link, False)
    nxt = np.where(link.any(1), np.argmin(np.where(link, boxes[None, :, 0], np.inf), axis=1), -1)
    # resolve: each box gets at most one predecessor (the nearest one)
    prev = -np.ones(n, int)
    for a in range(n):
        b = nxt[a]
        if b < 0:
            continue
        if prev[b] < 0 or boxes[a, 2] > boxes[prev[b], 2]:
            if prev[b] >= 0:
                nxt[prev[b]] = -1
            prev[b] = a
        else:
            nxt[a] = -1
    rows = []
    for start in np.where(prev < 0)[0]:
        chain = [start]
        while nxt[chain[-1]] >= 0 and len(chain) <= n:
            chain.append(nxt[chain[-1]])
        rows.append(Row(np.array(chain)))
    rows.sort(key=lambda r: med(bot[r.idx]))
    rows = merge_rows(rows, boxes, bot, h)
    return rows, tilt


FAR, RATIO, NEVER = 3.0, 2.0, 8.0     # long links: product widths, height ratio, hard cap


def linkable(boxes, far=FAR, ratio=RATIO, never=NEVER):
    """For every pair (left box, right box), whether the space between them may be a link. A link across more than `far` product widths of empty shelf needs two ends of
    similar height (within `ratio`): on frame 60 of the demo clip a two-box stack on one
    bay chained to boxes four times taller in the next bay, 11 widths away. No link spans
    more than `never` widths (frame 362: a stack layer linked to one box 14 widths away).
    The price: an empty stretch longer than 8 products splits its shelf in two rows and is
    not reported."""
    w = boxes[:, 2] - boxes[:, 0]
    h = boxes[:, 3] - boxes[:, 1]
    span = boxes[None, :, 0] - boxes[:, None, 2]
    hr = np.maximum(h[None], h[:, None]) / np.maximum(np.minimum(h[None], h[:, None]), 1e-6)
    pw = (w[None] + w[:, None]) / 2
    return ((span <= far * pw) | (hr < ratio)) & (span <= never * pw)


def merge_rows(rows, boxes, bot, h):
    """Join chains that sit on the same shelf but did not link (an overlapping box broke
    the chain, or the products on one side stand further back). Two chains merge when no
    box of one sits over a box of the other (x overlap above 30% of the narrower box) and
    their de-tilted bottoms agree within 0.35 of the shorter chain's product height, or
    within 0.6 when their nearest boxes are less than half a product apart: on frame 540 the right half of the bottom shelf stands
    further back, 0.5 of a height higher, with one box of the left chain among them.
    Chains far apart merge only on the terms of `linkable`."""
    w = boxes[:, 2] - boxes[:, 0]
    # Each chain's medians are worked out once, and a pair that failed is not tried again:
    # with 50 chains in a frame, recomputing them took most of the rule's time.
    stat = lambda idx: (idx, med(h[idx]), med(w[idx]), med(bot[idx]))  # noqa: E731
    chains, apart = [stat(r.idx) for r in rows], set()

    def same_shelf(p, q):
        (a, ha, wa, ba), (b, hb, wb_, bb) = p, q
        off, low = abs(ba - bb), min(ha, hb)
        if off > 0.6 * low:
            return False
        wb = (wa + wb_) / 2
        ox = np.minimum(boxes[a, 2][:, None], boxes[b, 2][None]) - np.maximum(boxes[a, 0][:, None], boxes[b, 0][None])
        if (ox > 0.3 * np.minimum(w[a][:, None], w[b][None])).any():
            return False                              # a box of one sits over a box of the other
        near = -ox.max()                              # space between the nearest two boxes
        if off > (0.6 if near < 0.5 * wb else 0.35) * low:     # looser only when the chains touch
            return False
        return not (near > NEVER * wb or (near > FAR * wb and max(ha, hb) >= RATIO * low))

    def first_pair():
        for i, p in enumerate(chains):
            for j in range(i + 1, len(chains)):
                key = (id(p), id(chains[j]))
                if key in apart:
                    continue
                if same_shelf(p, chains[j]):
                    return i, j
                apart.add(key)
        return None

    gone = []                                         # keeps merged chains alive, so an id is never reused
    while (pair := first_pair()):
        i, j = pair
        idx = np.r_[chains[i][0], chains[j][0]]
        gone += [chains[i], chains[j]]
        chains[i] = stat(idx[np.argsort(boxes[idx, 0])])
        del chains[j]
    rows = [Row(c[0]) for c in chains]
    rows.sort(key=lambda r: med(bot[r.idx]))
    return rows


def supports(boxes):
    """For each box, the index of the box it stands on (stacked products), or -1.
    Box j supports box i when they touch: j's top within 0.12 of the smaller box's height
    of i's bottom, a horizontal overlap of at least half the narrower box, and similar
    sizes (stacks are the same item). A looser test (a quarter of the height, 30% overlap)
    took products on the shelf above as stacked on the ones below and chained five shelves
    into one row (geometry review, 2026-12-10, results/rows-check/README.md)."""
    h = boxes[:, 3] - boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    ox = np.minimum(boxes[None, :, 2], boxes[:, None, 2]) - np.maximum(boxes[None, :, 0], boxes[:, None, 0])
    hmin, hmax = np.minimum(h[None], h[:, None]), np.maximum(h[None], h[:, None])
    wmin, wmax = np.minimum(w[None], w[:, None]), np.maximum(w[None], w[:, None])
    ok = ((ox > 0.5 * wmin) & (np.abs(boxes[None, :, 1] - boxes[:, None, 3]) < 0.12 * hmin)
          & (hmax < 1.5 * hmin) & (wmax < 1.5 * wmin))
    np.fill_diagonal(ok, False)
    return np.where(ok.any(1), np.argmax(np.where(ok, ox, -np.inf), axis=1), -1)


def find_gaps(boxes, min_slots=0.8, min_row=5, ends=False, columns=False):
    """Shelves and gaps for one image.

    1. Boxes standing on another box (stacks) are set aside; the rest stand on a shelf.
    2. Shelf-standing boxes chain into rows by their bottom edges (`find_rows`).
    3. Stacked boxes join the row of the box they stand on.
    4. A gap is a stretch of the row that no box covers, at least `min_slots` product
       widths wide (product width: the mean of the two neighbours' widths).
    5. With `ends`, a row that stops at least `min_slots` widths short of where its
       neighbouring rows continue has an empty end.
    6. A gap must also be at least half the row's median product width (narrow products
       leave slivers). With `columns`, gaps stacked in one column across three or more
       rows count as structure (an upright, a door frame) and are dropped. Off by
       default: on open shelves such columns were mostly real empty slots (3 of 10 real
       gaps lost on test_1189, 3 of 4 on test_902), and the viewpoints it fixes (cooler
       doors) are outside what the guide supports.
    Rows with fewer than `min_row` boxes are dropped (short chains are stacks and strays)."""
    n = len(boxes)
    if n == 0:
        return [], 0.0
    sup = supports(boxes)
    floor = np.where(sup < 0)[0]
    rows, tilt = find_rows(boxes[floor])
    for r in rows:
        r.idx = floor[r.idx]
    owner = -np.ones(n, int)
    for k, r in enumerate(rows):
        owner[r.idx] = k
    for i in np.where(sup >= 0)[0]:
        j, hops = i, 0
        while sup[j] >= 0 and hops < 10:
            j, hops = sup[j], hops + 1
        if owner[j] >= 0:
            rows[owner[j]].idx = np.r_[rows[owner[j]].idx, i]
    rows = fold_stack_rows(rows, boxes, tilt)
    rows = [r for r in rows if len(r) >= min_row and not is_column(r, boxes)]
    w = boxes[:, 2] - boxes[:, 0]
    for k, r in enumerate(rows):
        r.idx = r.idx[np.argsort(boxes[r.idx, 0])]
        b = boxes[r.idx]
        wm = med(w[r.idx])
        reach = np.maximum.accumulate(b[:, 2])     # right edge covered so far
        for i in range(len(r) - 1):
            g = b[i + 1, 0] - reach[i]
            if g <= 0:
                continue
            li = r.idx[np.argmax(b[: i + 1, 2])]    # the box that reaches furthest right
            pw = (w[li] + w[r.idx[i + 1]]) / 2
            if g >= min_slots * pw and g >= 0.5 * wm:
                lb, rb = boxes[li], b[i + 1]
                r.gaps.append(Gap(reach[i], min(lb[1], rb[1]), b[i + 1, 0], max(lb[3], rb[3]), k, g / pw))
    if ends and len(rows) >= 2:
        add_end_gaps(rows, boxes, min_slots)
    for r in rows:
        fit_gaps(r, boxes, tilt, min_slots)
    if columns:
        drop_columns(rows)
    return rows, tilt


def is_column(row, boxes, widths=3.0, heights=4.0):
    """A row less than `widths` product widths wide and more than `heights` product heights
    tall is a column, not a shelf: a hanging strip of sachets whose items stand on each
    other (frame 180 of the demo clip, 11 boxes in a column across three shelves). The
    height test keeps a narrow shelf of two facings stacked three high."""
    b = boxes[row.idx]
    wide = b[:, 2].max() - b[:, 0].min()
    tall = b[:, 3].max() - b[:, 1].min()
    return wide < widths * med(b[:, 2] - b[:, 0]) and tall > heights * med(b[:, 3] - b[:, 1])


def drop_columns(rows, min_rows=3):
    """Gaps in three or more different rows that overlap in x by more than half the
    narrower one form a column: an upright, a cooler door frame or the edge of a bay,
    not empty slots. Drop every gap in such a column."""
    gaps = [g for r in rows for g in r.gaps]
    bad = set()
    for i, g in enumerate(gaps):
        rows_hit = {g.row}
        mates = [i]
        for j, o in enumerate(gaps):
            if j == i or o.row == g.row:
                continue
            ov = min(g.x2, o.x2) - max(g.x1, o.x1)
            if ov > 0.5 * min(g.x2 - g.x1, o.x2 - o.x1):
                rows_hit.add(o.row)
                mates.append(j)
        if len(rows_hit) >= min_rows:
            bad.update(mates)
    drop = {id(gaps[i]) for i in bad}
    for r in rows:
        r.gaps = [g for g in r.gaps if id(g) not in drop]


def fold_stack_rows(rows, boxes, tilt=0.0, share=0.5, lift=1.1):
    """Decide stacking per row as well as per box. A row whose boxes mostly rest on the
    boxes of one row beneath (loose test: x-overlap of 30%, bottom within a quarter of a
    height of a top) and whose bottom line sits at most `lift` of that row's median
    height above its bottom line is the upper layer of a stack: fold it into that row.
    The gap between the boxes can't tell them apart (stack layers 0.11-0.28 of a height
    from the camera's angle, shelves 0.22-0.28 on test_760 and test_2719), but the
    distance between bottom lines can: one box height for a stack layer (33 px on 33 px
    boxes, 34 on 44), a box plus the shelf board for the shelf above (144 on 112)."""
    if len(rows) < 2:
        return rows
    owner = -np.ones(len(boxes), int)
    for k, r in enumerate(rows):
        owner[r.idx] = k
    h = boxes[:, 3] - boxes[:, 1]
    w = boxes[:, 2] - boxes[:, 0]
    bot = boxes[:, 3] - tilt * (boxes[:, 0] + boxes[:, 2]) / 2     # de-tilted bottoms
    # loose[i, j]: j's top lies near i's bottom, under at least 30% of the narrower box
    ox = np.minimum(boxes[None, :, 2], boxes[:, None, 2]) - np.maximum(boxes[None, :, 0], boxes[:, None, 0])
    loose = (ox > 0.3 * np.minimum(w[None], w[:, None])) & (np.abs(boxes[None, :, 1] - boxes[:, None, 3]) < 0.25 * h[:, None])
    target = list(range(len(rows)))
    for k, r in enumerate(rows):
        below = loose[r.idx] & (owner >= 0) & (owner != k)
        on = below.any(1)
        hits = {}
        for j in np.argmax(np.where(below, ox[r.idx], -np.inf), axis=1)[on]:
            hits[owner[j]] = hits.get(owner[j], 0) + 1
        if not hits:
            continue
        s_, n = max(hits.items(), key=lambda kv: kv[1])
        rise = med(bot[rows[s_].idx]) - med(bot[r.idx])
        if n >= share * len(r) and 0 < rise < lift * med(h[rows[s_].idx]):
            target[k] = s_
    def root(k, hops=0):
        return k if target[k] == k or hops > len(rows) else root(target[k], hops + 1)
    merged = {}
    for k, r in enumerate(rows):
        merged.setdefault(root(k), []).append(r.idx)
    out = []
    for k in sorted(merged):
        rows[k].idx = np.concatenate(merged[k])
        out.append(rows[k])
    return out


def fit_gaps(row, boxes, tilt, min_slots):
    """Give each gap the row's own height (shelf line up by one median floor-standing
    product), then drop gaps that some other box covers: a product the row grouping missed
    still means the slot is not empty. What is left uncovered must still be at least
    `min_slots` product widths."""
    b = boxes[row.idx]
    h = med(b[:, 3] - b[:, 1])
    cx = (b[:, 0] + b[:, 2]) / 2
    base = med(b[:, 3] - tilt * cx)        # the shelf line, de-tilted
    keep = []
    for g in row.gaps:
        mid = (g.x1 + g.x2) / 2
        y2 = base + tilt * mid
        g.y1, g.y2 = y2 - h, y2
        pw = (g.x2 - g.x1) / g.slots
        # boxes whose vertical extent covers most of the gap's band
        oy = np.minimum(boxes[:, 3], g.y2) - np.maximum(boxes[:, 1], g.y1)
        ox = np.minimum(boxes[:, 2], g.x2) - np.maximum(boxes[:, 0], g.x1)
        cov = boxes[(oy > 0.2 * h) & (ox > 0)]      # even a low carton fills the slot
        free = [(g.x1, g.x2)]
        for c in cov:
            nxt = []
            for a, z in free:
                if c[2] <= a or c[0] >= z:
                    nxt.append((a, z))
                    continue
                if c[0] > a:
                    nxt.append((a, c[0]))
                if c[2] < z:
                    nxt.append((c[2], z))
            free = nxt
        if not free:
            continue
        a, z = max(free, key=lambda f: f[1] - f[0])
        if z - a >= min_slots * pw and z - a >= 0.5 * med(b[:, 2] - b[:, 0]):
            g.x1, g.x2, g.slots = a, z, (z - a) / pw
            keep.append(g)
    row.gaps = keep


def add_end_gaps(rows, boxes, min_slots):
    """A row whose neighbours above and below both continue past its end by at least
    `min_slots` product widths has an empty end, up to where the nearer neighbour stops.
    Top and bottom rows have one neighbour, which must then continue on its own."""
    starts = [boxes[r.idx, 0].min() for r in rows]
    stops = [boxes[r.idx, 2].max() for r in rows]
    w = boxes[:, 2] - boxes[:, 0]
    for k, r in enumerate(rows):
        nb = [j for j in (k - 1, k + 1) if 0 <= j < len(rows) and len(rows[j]) >= 5]
        if not nb:
            continue
        b = boxes[r.idx]
        pw = med(w[r.idx])
        left = max(starts[j] for j in nb)       # the nearer neighbour's start
        right = min(stops[j] for j in nb)
        if starts[k] - left >= min_slots * pw:
            r.gaps.insert(0, Gap(left, b[:, 1].min(), starts[k], b[:, 3].max(), k,
                                 (starts[k] - left) / pw, "end"))
        if right - stops[k] >= min_slots * pw:
            r.gaps.append(Gap(stops[k], b[:, 1].min(), right, b[:, 3].max(), k,
                              (right - stops[k]) / pw, "end"))


def edge_density(img, box, height=96, margin=0.1, drop_lines=False):
    """Share of edge pixels inside a gap box: printed packaging is busy, an empty shelf
    back is plain. The box is shrunk by `margin` on each side (to stay off the
    neighbours' edges) and resized to a fixed height so the measure does not depend on
    the photo's resolution. img is BGR, box x1, y1, x2, y2 in its pixels."""
    import cv2
    x1, y1, x2, y2 = box
    mx, my = (x2 - x1) * margin, (y2 - y1) * margin
    a, b = int(max(0, x1 + mx)), int(max(0, y1 + my))
    c, d = int(min(img.shape[1], x2 - mx)), int(min(img.shape[0], y2 - my))
    if c - a < 2 or d - b < 2:
        return 1.0
    p = cv2.cvtColor(img[b:d, a:c], cv2.COLOR_BGR2GRAY)
    w = max(8, round(p.shape[1] * height / p.shape[0]))
    p = cv2.resize(p, (w, height), interpolation=cv2.INTER_AREA)
    e = cv2.Canny(p, 60, 150)
    if drop_lines:
        # Tried for empty pusher slots, whose rails push the density over the threshold:
        # drop long straight lines before measuring. Not better on the blind audit (keeps
        # 17 of 20 empty gaps but 8 of 25 full ones, precision 0.68 against 0.78 without;
        # results/gaps-audit/edge_check_droplines.json), so it is off by default.
        ls = cv2.HoughLinesP(e, 1, np.pi / 180, 20, minLineLength=int(0.35 * height), maxLineGap=4)
        if ls is not None:
            m = np.zeros_like(e)
            for x1, y1, x2, y2 in ls.reshape(-1, 4):
                cv2.line(m, (int(x1), int(y1)), (int(x2), int(y2)), 255, 3)
            e = np.where(m > 0, 0, e)
    return float(e.mean() / 255)


def check_empty(img, rows, thr):
    """Keep only gaps that look empty (edge density below thr); returns the dropped ones."""
    dropped = []
    for r in rows:
        keep = []
        for g in r.gaps:
            g.edges = edge_density(img, g.box)
            (keep if g.edges < thr else dropped).append(g)
        r.gaps = keep
    return dropped


def all_gaps(rows):
    return [g for r in rows for g in r.gaps]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_gaps(found, ref, thr=0.3):
    """Greedy one-to-one match of found gaps to reference gaps by IoU.
    Returns (matched pairs, unmatched found, unmatched reference) as index lists."""
    pairs, used = [], set()
    cand = sorted(((iou(f.box, r.box), i, j) for i, f in enumerate(found) for j, r in enumerate(ref)),
                  reverse=True)
    fu = set()
    for v, i, j in cand:
        if v < thr:
            break
        if i in fu or j in used:
            continue
        pairs.append((i, j))
        fu.add(i)
        used.add(j)
    return pairs, [i for i in range(len(found)) if i not in fu], [j for j in range(len(ref)) if j not in used]
