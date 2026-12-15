"""Host-side tests for the staggeredsunset Windows light logger."""

import csv
import sys
import threading
from datetime import datetime
from pathlib import Path

import pytest

pytest.importorskip("serial")
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "staggeredsunset" / "logger"))
import light_logger as LG  # noqa: E402


def test_parse_ok_line():
    r = LG.parse_data_line("D,BOX1,12,942812,L2,1,423,63,428,200,3,1.52371,OK")
    assert r["box_id"] == "BOX1" and r["seq"] == 12 and r["t_start_ms"] == 942812
    assert (r["full"], r["ir"], r["gain_x"], r["integration_ms"]) == (423, 63, 428, 200)
    assert r["lux"] == pytest.approx(1.52371)


def test_parse_error_line_has_blanks():
    r = LG.parse_data_line("D,BOX1,5,,L3,2,,,25,100,1,,ERROR")
    assert r["full"] is None and r["ir"] is None and r["t_start_ms"] is None
    assert r["status"] == "ERROR"


@pytest.mark.parametrize("line", [
    "D,BOX1,12,942812,L2,1,423,63,428,200,3,1.5",          # too few fields
    "D,BOX1,x,942812,L2,1,423,63,428,200,3,1.5,OK",         # non-integer
    "D,BOX1,12,942812,L2,1,423,63,428,200,3,1.5,MAYBE",     # bad status
    "D,BOX1,12,942812,L2,1,,63,428,200,3,,OK",              # OK without counts
])
def test_parse_rejects_malformed(line):
    with pytest.raises(ValueError):
        LG.parse_data_line(line)


def test_board_clock_uses_minimum_latency_and_resets():
    c = LG.BoardClock()
    # True offset 1_000_000 ms; latencies 30, 5, 12 ms.
    for board_end, lat in ((100_000, 30), (101_000, 5), (102_000, 12)):
        c.update((1_000_000 + board_end + lat) / 1000, board_end)
    assert c.to_pc_s(101_500) == pytest.approx((1_000_000 + 101_500 + 5) / 1000)
    c.update(5000.0, 10)  # board clock jumped backwards -> restart
    assert len(c.offsets) == 1


def test_iso_has_utc_offset():
    s = LG.iso(1765756800.123)
    assert datetime.fromisoformat(s).utcoffset() is not None
    assert s.endswith(s[-6:]) and ".123" in s


T0 = 1765756800.0  # 2025-12-15 UTC; any realistic epoch (Windows rejects ~1970)


def test_port_logger_writes_rows_and_events(tmp_path):
    lg = LG.PortLogger("COMTEST", tmp_path, threading.Event())
    lg.handle_line(b"#HELLO firmware=x box=BOX7\r\n", T0 + 100.0)
    lg.handle_line(b"D,BOX7,0,1000,L1,0,46,12,25,100,1,4.29,OK\r\n", T0 + 101.2)
    lg.handle_line(b"D,BOX7,2,3000,L1,0,47,12,25,100,1,4.3,OK\r\n", T0 + 103.2)   # gap
    lg.handle_line(b"D,BOX7,3,,L1,0,,,25,100,1,,ERROR\r\n", T0 + 104.2)
    lg.handle_line(b"garbage\r\n", T0 + 104.3)
    lg.handle_line(b"D,BOX7,4,5000,L1,0,1\r\n", T0 + 105.0)                         # malformed
    lg.files.close()

    rows = list(csv.DictReader(open(tmp_path / "BOX7_light.csv", encoding="utf-8")))
    assert [r["seq"] for r in rows] == ["0", "2", "3"]
    assert rows[0]["full"] == "46" and rows[2]["status"] == "ERROR" and rows[2]["full"] == ""
    # window start = PC receive - (integration + latency); first point latency is 0
    start = datetime.fromisoformat(rows[0]["timestamp"]).timestamp()
    assert start == pytest.approx(T0 + 101.2 - 0.1, abs=1e-3)

    kinds = [r["kind"] for r in csv.DictReader(open(tmp_path / "BOX7_events.csv",
                                                    encoding="utf-8"))]
    assert kinds == ["HELLO", "seq_gap", "other", "malformed"]
    assert lg.problems == 3  # gap, ERROR row, malformed
