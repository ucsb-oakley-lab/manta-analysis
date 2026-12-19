"""Tests for the manual LED calibration script (no hardware needed)."""

import sys
from pathlib import Path

import pytest

pytest.importorskip("serial")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "staggeredsunset" / "analysis"))
import led_manual_steps as MS  # noqa: E402

T0 = 1765756800.0


def feed(rec, lines):
    for i, (tag, line) in enumerate(lines):
        rec.set_tag(*tag)
        rec.handle_line(line.encode() + b"\r\n", T0 + i)


def test_redo_attempts_are_kept_separate(tmp_path):
    rec = MS.Recorder("COMX", tmp_path / "raw.csv")
    lines = []
    seq = 0
    for attempt, full in ((1, 900), (2, 500)):          # first try wrong, redo correct
        for _ in range(5):
            lines.append(((50, "recording", attempt),
                          f"D,BOX1,{seq},{1000 * seq},L1,0,{full},10,25,100,1,1.0,OK"))
            seq += 1
    feed(rec, lines)
    rec._f.close()
    s1 = MS.summarize_level(rec.rows, "L1", 50, 1)
    s2 = MS.summarize_level(rec.rows, "L1", 50, 2)
    assert s1["n"] == s2["n"] == 5
    assert s1["median_brightness"] == pytest.approx(900 / 25)
    assert s2["median_brightness"] == pytest.approx(500 / 25)
    raw = (tmp_path / "raw.csv").read_text(encoding="utf-8").splitlines()
    assert raw[0].endswith("power_pct,phase,attempt") and len(raw) == 11


def test_settling_and_waiting_readings_are_excluded(tmp_path):
    rec = MS.Recorder("COMX", tmp_path / "raw.csv")
    feed(rec, [(("", "waiting", 0), "D,BOX1,0,0,L1,0,5000,10,25,100,1,1.0,OK"),
               ((10, "settling", 1), "D,BOX1,1,1000,L1,0,3000,10,25,100,1,1.0,OK"),
               ((10, "recording", 1), "D,BOX1,2,2000,L1,0,100,10,25,100,1,1.0,OK"),
               ((10, "recording", 1), "D,BOX1,3,3000,L1,0,,,25,100,1,,ERROR"),
               ((10, "recording", 1), "D,BOX1,4,4000,L1,0,36863,10,25,100,1,,SATURATED")])
    rec._f.close()
    s = MS.summarize_level(rec.rows, "L1", 10, 1)
    assert (s["n"], s["n_ok"], s["n_error"], s["n_saturated"]) == (3, 1, 1, 1)
    assert s["median_brightness"] == pytest.approx(4.0)


def test_below_detection_level(tmp_path):
    rec = MS.Recorder("COMX", tmp_path / "raw.csv")
    feed(rec, [((0, "recording", 1), f"D,BOX1,{i},{1000 * i},L1,0,3,1,9876,600,6,,BELOW_DETECTION")
               for i in range(4)])
    rec._f.close()
    s = MS.summarize_level(rec.rows, "L1", 0, 1)
    assert s["below_detection"] is True and s["median_brightness"] == ""


def test_check_warnings():
    prev = {"power_pct": 20, "median_brightness": 10.0}
    ok = {"n": 20, "n_saturated": 0, "n_error": 0, "cv_pct": 1.0, "median_brightness": 5.0}
    assert MS.check(ok, prev, 20) == []
    bad = dict(ok, n=3, n_saturated=2, cv_pct=12.0, median_brightness=11.0)
    w = " | ".join(MS.check(bad, prev, 20))
    assert "only 3" in w and "saturated" in w and "unstable" in w and "not dimmer" in w
