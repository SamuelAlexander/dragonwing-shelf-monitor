"""The blind audit as a chart: the edge density of its 45 judged gaps, empty ones and the rest,
and the limit taken from the first audit. Needs the author's brand files (scripts/look.py).

    python scripts/render_audit.py --out images/audit-edges.png
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import look as LK  # noqa: E402  (puts the brand files on the path)
from look import F, T  # noqa: E402
import charts as C  # noqa: E402


def swarm(xs, gap, step):
    """A height for each value, so that dots closer than gap along x sit on separate levels."""
    out, last = [], {}
    for x in xs:
        level = next(v for v in (0, 1, -1, 2, -2, 3, -3) if x - last.get(v, -9) >= gap)
        last[level] = x
        out.append(level * step)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", default="results/gaps-audit/edge_check.json")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    d = json.load(open(a.check))
    thr, au = d["threshold_from_audit1"], d["audit2_heldout"]
    rows = [(1.0, sorted(au["edges_empty"]), F.AQUA, "Empty slot", au["kept_empty"], au["empty"]),
            (0.0, sorted(au["edges_not_empty"]), F.PINK, "Not empty", au["kept_not_empty"], au["not_empty"])]

    def plot(fig, ax):
        ax.set_xlim(-0.006, 0.35)
        ax.set_ylim(-0.55, 1.62)
        ax.grid(False)
        ax.set_yticks([])
        ax.set_xticks([0, 0.1, 0.2])
        ax.axvline(thr, ymax=0.94, color=C.hexc(T.ACCENT), lw=C.px(5), zorder=2)
        text = dict(color=C.hexc(T.TEXT), va="center")
        ax.text(thr - 0.003, 1.57, "Kept", ha="right", fontsize=C.px(34), fontweight="bold", **text)
        ax.text(thr + 0.003, 1.57, "Rejected", ha="left", fontsize=C.px(34), fontweight="bold", **text)
        for y, xs, color, name, kept, n in rows:
            assert kept == sum(x < thr for x in xs) and n == len(xs)
            ax.scatter(xs, [y + v for v in swarm(xs, 0.0062, 0.115)], s=C.px(26) ** 2, color=C.hexc(color), edgecolors=C.hexc(T.INK), linewidths=C.px(2), zorder=3)
            ax.text(0.348, y + 0.12, name, ha="right", fontsize=C.px(40), fontweight="extra bold", **{**text, "color": C.hexc(color)})
            ax.text(0.348, y - 0.13, f"{kept} of {n} kept", ha="right", fontsize=C.px(34), **text)
        ax.set_xlabel(f"Share of edge pixels in the gap (limit {thr})", fontsize=C.px(30), color=C.hexc(T.TEXT_2), labelpad=C.px(14))

    C.chart(a.out, "Empty slots look plain", "Each dot is a gap the blind audit could judge, 45 in all",
            ["Edge density of gaps in SKU-110K test photos"], plot, seed=LK.SEED, left=10)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
