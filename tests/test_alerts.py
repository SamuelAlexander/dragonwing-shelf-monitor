"""Persistence rule: a steady gap fires once after the hold time; a one-frame flicker and a
gap that blinks out for longer than the grace time never fire. Run: python tests/test_alerts.py"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "scripts"))
from alerts import GapTracker  # noqa: E402


def gap(x, row=0):
    return {"box": (x, 100.0, x + 60.0, 200.0), "row": row, "slots": 1.2, "span": (3.0, 4.2)}


def run(frames, fps=30, **kw):
    trk, fired = GapTracker(**kw), []
    for i, gs in enumerate(frames):
        fired += [(i, tr.id) for tr in trk.update(i / fps, gs)]
    return fired


def test_steady_gap_fires_once():
    fired = run([[gap(500 + i * 0.3)] for i in range(150)], hold=2.0)
    assert len(fired) == 1 and fired[0][0] == 60, fired


def test_flicker_never_fires():
    frames = [[] for _ in range(150)]
    for i in range(0, 150, 10):
        frames[i] = [gap(300)]           # one frame in ten
    assert run(frames, hold=2.0, grace=0.2) == []


def test_short_dropouts_are_bridged():
    frames = [[gap(500)] if i % 7 else [] for i in range(90)]   # misses one frame in seven
    assert len(run(frames, hold=2.0, grace=0.5)) == 1


def test_row_number_change_is_the_same_gap():
    frames = [[gap(500, row=i % 2)] for i in range(90)]          # same place, its row renumbered
    assert len(run(frames, hold=2.0, grace=0.5)) == 1


def test_one_space_reported_by_two_rows_alerts_once():
    twice = [gap(500, row=3), gap(502, row=4)]
    assert len(run([twice if i % 3 == 0 else [gap(501, row=4)] for i in range(200)], hold=2.0)) == 1


def test_a_copy_at_another_height_alerts_once():
    """The demo clip's last case: the row below reports the same bare stretch, lower down (IoU 0.26)."""
    a = dict(gap(0), box=(1091.0, 911.0, 1247.0, 971.0), row=6)
    b = dict(gap(0), box=(1100.0, 948.0, 1247.0, 995.0), row=7)
    assert len(run([[a, b] for _ in range(90)], hold=2.0)) == 1
    assert len(run([[a] if i % 2 else [b] for i in range(90)], hold=2.0, grace=0.5)) == 1


def test_copies_that_start_apart_alert_once():
    lo = dict(gap(0), box=(1100.0, 948.0, 1247.0, 995.0), row=7)
    up = [dict(gap(0), box=(1100.0, 899.0 + min(i, 12), 1247.0, 947.0 + 2 * min(i, 12)), row=6) for i in range(90)]
    assert len(run([[lo, up[i]] for i in range(90)], hold=2.0)) == 1


def test_two_places_are_two_gaps():
    assert len(run([[gap(500), gap(700)] for _ in range(90)], hold=2.0)) == 2


def test_cut_starts_the_timer_again():
    trk = GapTracker(hold=2.0)
    for i in range(60):                                          # not yet 2 s
        assert not trk.update(i / 30, [gap(500)])
    trk.cut()
    assert not trk.update(60 / 30, [gap(500)])


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
