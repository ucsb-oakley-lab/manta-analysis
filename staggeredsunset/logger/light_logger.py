"""Windows logger for the staggeredsunset light-sensor Feathers.

Reads the firmware's serial output from one or more Feathers, adds PC wall-clock
timestamps, writes one CSV per box, and shows the latest readings in the terminal.

Usage (from the repo root):
    python staggeredsunset/logger/light_logger.py --port COM3
    python staggeredsunset/logger/light_logger.py --port COM3 --port COM5 --outdir D:\\light_data
    python staggeredsunset/logger/light_logger.py --port COM3 --duration-h 14

Stop with Ctrl-C. Requires: pyserial.

Output: <outdir>/<session start>/<box_id>_light.csv   one row per sensor reading
        <outdir>/<session start>/<box_id>_events.csv  board metadata (#HELLO, #CONFIG,
                                                      #ERR ...), reconnects, gaps
Each Feather is identified by the box_id it reports, not by its COM port, so files
stay correct even if Windows renumbers ports.

Timestamps
----------
timestamp    start of the integration window, PC clock, ISO 8601 with UTC offset.
             Derived from the board's own clock (t_start_ms) mapped onto PC time, which
             removes USB/serial latency jitter. Typically within ~10-20 ms of true.
pc_received  when the PC received the line (always slightly later than the window end).
The window is [timestamp, timestamp + integration_ms]. Absolute accuracy depends on the
PC clock: keep Windows time sync enabled (check with `w32tm /query /status`).
"""

import argparse
import csv
import ctypes
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import serial

FIRMWARE_FIELDS = ["box_id", "seq", "t_start_ms", "sensor_id", "channel", "full", "ir",
                   "gain_x", "integration_ms", "level", "lux", "status"]
INT_FIELDS = ("seq", "t_start_ms", "channel", "full", "ir", "gain_x", "integration_ms",
              "level")
STATUSES = ("OK", "SATURATED", "BELOW_DETECTION", "ERROR")

CSV_FIELDS = ["timestamp", "pc_received", "box_id", "seq", "sensor_id", "channel",
              "full", "ir", "gain_x", "integration_ms", "level", "lux", "status",
              "t_start_ms", "port"]
EVENT_FIELDS = ["pc_time", "port", "kind", "message"]

SILENCE_S = 10        # reopen the port if nothing arrives for this long
RETRY_S = 2           # wait between reconnect attempts
FSYNC_S = 10          # force data to disk at least this often


def iso(epoch_s):
    """Local time with UTC offset, millisecond precision. The offset is computed for
    that instant, so daylight-saving changes are handled."""
    return datetime.fromtimestamp(epoch_s).astimezone().isoformat(timespec="milliseconds")


def parse_data_line(line):
    """Parse a 'D,...' firmware line into a dict. Raises ValueError if malformed."""
    parts = line.split(",")
    if parts[0] != "D" or len(parts) != len(FIRMWARE_FIELDS) + 1:
        raise ValueError(f"expected {len(FIRMWARE_FIELDS) + 1} fields, got {len(parts)}")
    rec = dict(zip(FIRMWARE_FIELDS, parts[1:]))
    for k in INT_FIELDS:
        v = rec[k]
        if v == "":
            if k in ("t_start_ms", "full", "ir"):  # blank on ERROR lines
                rec[k] = None
                continue
            raise ValueError(f"{k} is empty")
        rec[k] = int(v)
    rec["lux"] = float(rec["lux"]) if rec["lux"] else None
    if rec["status"] not in STATUSES:
        raise ValueError(f"unknown status {rec['status']!r}")
    if rec["status"] != "ERROR" and (rec["full"] is None or rec["ir"] is None):
        raise ValueError("missing counts on a non-ERROR line")
    return rec


class BoardClock:
    """Maps the board's monotonic milliseconds onto PC epoch time.

    For every reading, (PC receive time - board time at integration end) equals the
    clock offset plus a transmission delay that is never negative. The minimum over a
    recent window is therefore the best estimate of the offset. A sliding window
    (about 2 minutes at 3 lines/s) tracks crystal drift of the board clock.
    """

    def __init__(self, window=400):
        self.offsets = deque(maxlen=window)
        self.last_board_ms = None

    def reset(self):
        self.offsets.clear()
        self.last_board_ms = None

    def update(self, pc_s, board_end_ms):
        if self.last_board_ms is not None and board_end_ms < self.last_board_ms - 5000:
            self.reset()  # board clock went backwards: the board restarted
        self.last_board_ms = board_end_ms
        self.offsets.append(pc_s * 1000.0 - board_end_ms)

    def to_pc_s(self, board_ms):
        if not self.offsets:
            return None
        return (board_ms + min(self.offsets)) / 1000.0


class BoxFiles:
    """CSV data + events files for one box in the session directory."""

    def __init__(self, session_dir, box_id):
        self.box_id = box_id
        self.data_path = session_dir / f"{box_id}_light.csv"
        self.events_path = session_dir / f"{box_id}_events.csv"
        self._data_f = self._open(self.data_path, CSV_FIELDS)
        self._events_f = self._open(self.events_path, EVENT_FIELDS)
        self.data = csv.writer(self._data_f)
        self.events = csv.writer(self._events_f)
        self._last_sync = time.monotonic()

    @staticmethod
    def _open(path, header):
        new = not path.exists()
        f = open(path, "a", newline="", encoding="utf-8")
        if new:
            csv.writer(f).writerow(header)
        return f

    def flush(self, force=False):
        self._data_f.flush()
        self._events_f.flush()
        if force or time.monotonic() - self._last_sync >= FSYNC_S:
            os.fsync(self._data_f.fileno())
            os.fsync(self._events_f.fileno())
            self._last_sync = time.monotonic()

    def close(self):
        self.flush(force=True)
        self._data_f.close()
        self._events_f.close()


class PortLogger(threading.Thread):
    def __init__(self, port, session_dir, stop_event):
        super().__init__(name=f"logger-{port}", daemon=True)
        self.port = port
        self.session_dir = session_dir
        self.stop_event = stop_event
        self.clock = BoardClock()
        self.files = None
        self.pending_events = []     # events seen before the box ID is known
        self.lock = threading.Lock()
        # state shown in the terminal display
        self.connected = False
        self.box_id = None
        self.latest = {}             # sensor_id -> (record, pc_received)
        self.rows = 0
        self.problems = 0
        self.reconnects = 0
        self.last_rx = None
        self.last_problem = ""
        self.last_seq = None

    # ---- events ----
    def event(self, kind, message, problem=False):
        row = [iso(time.time()), self.port, kind, message]
        if problem:
            with self.lock:
                self.problems += 1
                self.last_problem = f"{row[0][11:19]} {kind}: {message}"[:110]
        if self.files:
            self.files.events.writerow(row)
            self.files.flush()
        else:
            self.pending_events.append(row)

    def _ensure_files(self, box_id):
        if self.files and self.files.box_id == box_id:
            return
        if self.files:
            self.event("box_changed", f"{self.files.box_id} -> {box_id}", problem=True)
            self.files.close()
        self.files = BoxFiles(self.session_dir, box_id)
        for row in self.pending_events:
            self.files.events.writerow(row)
        self.pending_events.clear()
        with self.lock:
            self.box_id = box_id
            self.latest.clear()
        self.last_seq = None
        self.clock.reset()

    # ---- line handling ----
    def handle_line(self, raw, pc_s):
        line = raw.decode("ascii", errors="replace").strip()
        if not line:
            return
        if line.startswith("#"):
            kind = line[1:].split(" ", 1)[0]
            if kind == "HELLO":
                self.clock.reset()
                box = dict(kv.split("=", 1) for kv in line.split()[1:] if "=" in kv).get("box")
                if box:
                    self._ensure_files(box)
            self.event(kind, line, problem=kind in ("ERR", "FATAL", "WARN"))
            return
        if not line.startswith("D,"):
            self.event("other", line)  # e.g. CircuitPython boot banner
            return
        try:
            rec = parse_data_line(line)
        except ValueError as e:
            self.event("malformed", f"{e}: {line[:200]}", problem=True)
            return

        self._ensure_files(rec["box_id"])
        if self.last_seq is not None and rec["seq"] != self.last_seq:
            if rec["seq"] < self.last_seq:
                self.event("seq_reset", f"seq {self.last_seq} -> {rec['seq']} (board restarted)",
                           problem=True)
                self.clock.reset()
            elif rec["seq"] > self.last_seq + 1:
                self.event("seq_gap", f"missing cycles {self.last_seq + 1}..{rec['seq'] - 1}",
                           problem=True)
        self.last_seq = rec["seq"]

        if rec["t_start_ms"] is not None:
            self.clock.update(pc_s, rec["t_start_ms"] + rec["integration_ms"])
            start_s = self.clock.to_pc_s(rec["t_start_ms"])
        else:  # ERROR line: no integration happened; use receive time
            start_s = pc_s
        self.files.data.writerow([
            iso(start_s), iso(pc_s), rec["box_id"], rec["seq"], rec["sensor_id"],
            rec["channel"], _blank(rec["full"]), _blank(rec["ir"]), rec["gain_x"],
            rec["integration_ms"], rec["level"], _blank(rec["lux"]), rec["status"],
            _blank(rec["t_start_ms"]), self.port])
        self.files.flush()
        with self.lock:
            self.latest[rec["sensor_id"]] = (rec, pc_s)
            self.rows += 1
        if rec["status"] == "ERROR":
            with self.lock:
                self.problems += 1
                self.last_problem = f"{iso(pc_s)[11:19]} sensor {rec['sensor_id']} ERROR"

    # ---- serial loop ----
    def _open(self):
        s = serial.Serial()
        s.port = self.port
        s.baudrate = 115200
        s.timeout = 1
        # DTR/RTS drive the Feather's reset circuit; keep them released so opening the
        # port does not restart the board.
        s.dtr = False
        s.rts = False
        s.open()
        return s

    def run(self):
        first = True
        while not self.stop_event.is_set():
            try:
                ser = self._open()
            except serial.SerialException as e:
                with self.lock:
                    self.connected = False
                self.event("open_failed", str(e), problem=not first)
                first = False
                self.stop_event.wait(RETRY_S)
                continue
            if not first:
                with self.lock:
                    self.reconnects += 1
            first = False
            self.event("connected", f"opened {self.port}")
            with self.lock:
                self.connected = True
            last_rx = time.monotonic()
            buf = b""
            try:
                while not self.stop_event.is_set():
                    chunk = ser.readline()
                    pc_s = time.time()
                    if chunk:
                        buf += chunk
                        last_rx = time.monotonic()
                        with self.lock:
                            self.last_rx = pc_s
                        if buf.endswith(b"\n"):
                            self.handle_line(buf, pc_s)
                            buf = b""
                        elif len(buf) > 4096:
                            self.event("malformed", "overlong line discarded", problem=True)
                            buf = b""
                    elif time.monotonic() - last_rx > SILENCE_S:
                        self.event("silence", f"no data for {SILENCE_S} s; reopening port",
                                   problem=True)
                        break
            except (serial.SerialException, OSError) as e:
                self.event("disconnected", str(e), problem=True)
            finally:
                with self.lock:
                    self.connected = False
                try:
                    ser.close()
                except Exception:
                    pass
            self.stop_event.wait(RETRY_S)
        self.event("stopped", "logger stopped")
        if self.files:
            self.files.close()


def _blank(v):
    return "" if v is None else v


# ---- terminal display ----
def render(loggers, started, session_dir):
    now = time.time()
    out = [f"staggeredsunset light logger   {iso(now)}   running {_dur(now - started)}",
           f"Saving to: {session_dir}", ""]
    for lg in loggers:
        with lg.lock:
            state = "connected" if lg.connected else "NOT CONNECTED"
            age = f"{now - lg.last_rx:.1f} s ago" if lg.last_rx else "never"
            out.append(f"{lg.box_id or '(box ?)'} on {lg.port}: {state} | rows {lg.rows} | "
                       f"problems {lg.problems} | reconnects {lg.reconnects} | last data {age}")
            out.append(f"  {'sensor':<7}{'status':<16}{'full':>7}{'ir':>7}{'gain':>7}"
                       f"{'int ms':>8}{'lux':>12}{'age s':>7}")
            for sid in sorted(lg.latest):
                rec, t = lg.latest[sid]
                lux = "" if rec["lux"] is None else f"{rec['lux']:.4g}"
                out.append(f"  {sid:<7}{rec['status']:<16}{_blank(rec['full']):>7}"
                           f"{_blank(rec['ir']):>7}{rec['gain_x']:>7}{rec['integration_ms']:>8}"
                           f"{lux:>12}{now - t:>7.1f}")
            if lg.last_problem:
                out.append(f"  last problem: {lg.last_problem}")
        out.append("")
    out.append("Ctrl-C to stop.")
    return "\x1b[H\x1b[J" + "\n".join(out)


def _dur(s):
    s = int(s)
    return f"{s // 3600}h{s % 3600 // 60:02d}m{s % 60:02d}s"


def keep_awake(on):
    """Stop Windows from sleeping while logging (display may still turn off)."""
    if os.name != "nt":
        return
    ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
    flags = ES_CONTINUOUS | (ES_SYSTEM_REQUIRED if on else 0)
    ctypes.windll.kernel32.SetThreadExecutionState(flags)


def main():
    ap = argparse.ArgumentParser(description="Log staggeredsunset light sensors to CSV.")
    ap.add_argument("--port", action="append", required=True,
                    help="Serial port of a Feather, e.g. COM3. Repeat for several boxes.")
    ap.add_argument("--outdir", default=str(Path.home() / "Documents" / "staggeredsunset_data"),
                    help="Folder for session folders (default: %(default)s)")
    ap.add_argument("--duration-h", type=float, default=None,
                    help="Stop automatically after this many hours.")
    ap.add_argument("--plain", action="store_true",
                    help="Print a short status line every 10 s instead of redrawing the screen.")
    args = ap.parse_args()

    started = time.time()
    session_dir = Path(args.outdir) / datetime.fromtimestamp(started).strftime("%Y%m%d_%H%M%S")
    session_dir.mkdir(parents=True, exist_ok=False)

    if os.name == "nt":
        os.system("")  # enable ANSI escape handling in the Windows console
        # A process can inherit "ignore Ctrl-C" from whatever launched it (e.g. some
        # IDEs, schedulers, or Start-Process from a non-interactive shell). Re-enable it
        # so Ctrl-C always stops the logger cleanly.
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
    keep_awake(True)
    stop = threading.Event()
    loggers = [PortLogger(p, session_dir, stop) for p in dict.fromkeys(args.port)]
    for lg in loggers:
        lg.start()

    print(f"Logging to {session_dir}")
    end = started + args.duration_h * 3600 if args.duration_h else None
    try:
        while True:
            if end and time.time() >= end:
                break
            if args.plain:
                for lg in loggers:
                    with lg.lock:
                        print(f"{iso(time.time())[:19]} {lg.box_id or lg.port}: rows {lg.rows} "
                              f"problems {lg.problems} connected {lg.connected}")
                time.sleep(10)
            else:
                sys.stdout.write(render(loggers, started, session_dir))
                sys.stdout.flush()
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    finally:
        stop.set()
        for lg in loggers:
            lg.join(timeout=5)
        keep_awake(False)
        print(f"\nStopped. Data in {session_dir}")
        for lg in loggers:
            print(f"  {lg.box_id or lg.port}: {lg.rows} rows, {lg.problems} problems, "
                  f"{lg.reconnects} reconnects")


if __name__ == "__main__":
    main()
