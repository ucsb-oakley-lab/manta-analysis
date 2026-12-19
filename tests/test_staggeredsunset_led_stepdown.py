"""Tests for the LED step-down analysis using a synthetic logger recording."""

import csv
import random
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "staggeredsunset" / "analysis"))
import led_stepdown as SD  # noqa: E402

FIELDS = ["timestamp", "pc_received", "box_id", "seq", "sensor_id", "channel", "full", "ir",
          "gain_x", "integration_ms", "level", "lux", "status", "t_start_ms", "port"]
LADDER = [(1, 100), (25, 100), (25, 600), (428, 200), (428, 600), (9876, 200), (9876, 600)]
T0 = datetime(2026, 12, 18, 18, 0, tzinfo=timezone(timedelta(hours=-8)))


def led(pct, scale):
    """Nonlinear LED response, normalized brightness units."""
    return scale * (pct / 100) ** 2.2


def setting_for(y):
    best = LADDER[0]
    for g, t in LADDER:
        mc = 36863 if t == 100 else 65535
        if y * g * t / 100 < 0.8 * mc:
            best = (g, t)
    return best


def write_session(path, levels, step_s=20, lead_dark_s=15, trailing_restart=True, seed=1):
    rnd = random.Random(seed)
    sensors = {"L1": 400.0, "L3": 90.0}
    timeline = [("dark", lead_dark_s)]
    for i, p in enumerate(levels):
        if i:
            timeline.append(("trans", 2, levels[i - 1], p))
        timeline.append((p, step_s))
    if trailing_restart:
        timeline.append((levels[0], 10))
    rows, t, seq = [], T0, 0
    for seg in timeline:
        dur = seg[1]
        for k in range(dur):
            for sid, scale in sensors.items():
                if seg[0] == "dark":
                    y = 0
                elif seg[0] == "trans":
                    y = led((seg[2] + seg[3]) / 2, scale)   # mid-fade reading
                else:
                    y = led(seg[0], scale)
                y *= 1 + rnd.gauss(0, 0.01)
                g, it = setting_for(max(y, 1e-9))
                full = int(round(y * g * it / 100))
                status = "BELOW_DETECTION" if full <= 10 else "OK"
                rows.append({"timestamp": (t).isoformat(timespec="milliseconds"),
                             "pc_received": "", "box_id": "BOX1", "seq": seq, "sensor_id": sid,
                             "channel": 0, "full": full, "ir": full // 5, "gain_x": g,
                             "integration_ms": it, "level": 0,
                             "lux": "" if status != "OK" else round(y * 2, 3),
                             "status": status, "t_start_ms": "", "port": "COMX"})
            t += timedelta(seconds=1)
            seq += 1
    path.mkdir(parents=True, exist_ok=True)
    with open(path / "BOX1_light.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    return sensors


def test_full_ramp_is_labelled_correctly(tmp_path):
    sensors = write_session(tmp_path / "s", SD.DEFAULT_LEVELS)
    SD.main(["--session", str(tmp_path / "s")])
    out = tmp_path / "s" / "led_stepdown"
    rows = list(csv.DictReader(open(out / "led_stepdown_summary.csv", encoding="utf-8")))
    assert (out / "led_stepdown.png").exists() and (out / "BOX1_light.csv").exists()
    for sid, scale in sensors.items():
        mine = [r for r in rows if r["sensor_id"] == sid]
        assert [int(r["power_pct"]) for r in mine] == SD.DEFAULT_LEVELS
        for r in mine:
            if r["below_detection"] == "True":
                assert int(r["power_pct"]) == 0
                continue
            expected = led(int(r["power_pct"]), scale)
            assert float(r["median_brightness"]) == pytest.approx(expected, rel=0.03)
            assert float(r["relative_to_max"]) == pytest.approx(
                (int(r["power_pct"]) / 100) ** 2.2, rel=0.03)


def test_missing_step_is_reported_not_guessed(tmp_path, capsys):
    levels = [l for l in SD.DEFAULT_LEVELS if l != 50]   # controller skipped 50%
    write_session(tmp_path / "s", levels, trailing_restart=False)
    with pytest.raises(SystemExit):
        SD.main(["--session", str(tmp_path / "s")])
    assert "found only" in capsys.readouterr().err


def test_short_spike_does_not_split_a_plateau():
    t = T0
    rs = []
    for k in range(30):
        y = 50.0 if k != 12 else 200.0
        rs.append(SD.Reading(t + timedelta(seconds=k), y, "OK", 25, 100, None))
    ps = SD.find_plateaus(rs, tol=0.02, min_s=5)
    assert len(ps) == 1 and ps[0].median == pytest.approx(50.0)
