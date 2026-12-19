"""Manual LED calibration: you set each power %, the script records the brightness.

For LED controllers that cannot hold timed steps. For every level the script asks you
to set that power %, waits for Enter, lets the sensors settle, records for a fixed time,
then summarizes and moves on. Talks to the Feather directly, so do not run
light_logger.py on the same port at the same time.

Usage (from the repo root):
    python staggeredsunset/analysis/led_manual_steps.py --port COM3 --sensors L1
    python staggeredsunset/analysis/led_manual_steps.py --port COM3 --levels 100,50,10,0 --record-s 30

At each prompt:  Enter = level is set, start   s = skip this level   q = finish now
After a level with warnings:  Enter = accept   r = redo the level

Outputs (default: Documents/staggeredsunset_data/<date_time>_led_manual/):
    led_manual_raw.csv        every reading, tagged with power_pct, phase and attempt
    led_manual_summary.csv    one row per sensor x power level (accepted attempts)
    led_manual.png            time series + power-vs-brightness graph
Brightness is full / (gain_x * integration_ms / 100), as in led_stepdown.py.
"""

import argparse
import csv
import ctypes
import os
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import serial

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "logger"))
sys.path.insert(0, str(HERE))
import light_logger as LG  # noqa: E402
import led_stepdown as SD  # noqa: E402

DEFAULT_LEVELS = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 8, 6, 4, 2, 0]
RAW_FIELDS = LG.CSV_FIELDS + ["power_pct", "phase", "attempt"]
CV_WARN_PCT = 5.0


class Recorder(threading.Thread):
    """Reads the Feather continuously and tags each reading with the current phase."""

    def __init__(self, port, raw_path):
        super().__init__(daemon=True)
        self.port = port
        self.stop_event = threading.Event()
        self.lock = threading.Lock()
        self.clock = LG.BoardClock()
        self.tag = ("", "waiting", 0)       # (power_pct, phase, attempt)
        self.rows = []                      # list of dicts, same keys as RAW_FIELDS + parsed
        self.latest = {}
        self.connected = False
        self.last_problem = ""
        self._f = open(raw_path, "w", newline="", encoding="utf-8")
        self._w = csv.writer(self._f)
        self._w.writerow(RAW_FIELDS)

    def set_tag(self, power_pct, phase, attempt):
        with self.lock:
            self.tag = (power_pct, phase, attempt)

    def handle_line(self, raw, pc_s):
        line = raw.decode("ascii", errors="replace").strip()
        if line.startswith("#"):
            if line.startswith("#HELLO"):
                self.clock.reset()
            elif line.startswith(("#ERR", "#FATAL", "#WARN")):
                self.last_problem = line[:120]
            return
        if not line.startswith("D,"):
            return
        try:
            rec = LG.parse_data_line(line)
        except ValueError as e:
            self.last_problem = f"malformed line: {e}"
            return
        if rec["t_start_ms"] is not None:
            self.clock.update(pc_s, rec["t_start_ms"] + rec["integration_ms"])
            start_s = self.clock.to_pc_s(rec["t_start_ms"])
        else:
            start_s = pc_s
        with self.lock:
            pct, phase, attempt = self.tag
            row = [LG.iso(start_s), LG.iso(pc_s), rec["box_id"], rec["seq"], rec["sensor_id"],
                   rec["channel"], LG._blank(rec["full"]), LG._blank(rec["ir"]), rec["gain_x"],
                   rec["integration_ms"], rec["level"], LG._blank(rec["lux"]), rec["status"],
                   LG._blank(rec["t_start_ms"]), self.port, pct, phase, attempt]
            self._w.writerow(row)
            self._f.flush()
            rec.update(start=datetime.fromisoformat(row[0]), power_pct=pct, phase=phase,
                       attempt=attempt)
            self.rows.append(rec)
            self.latest[rec["sensor_id"]] = rec

    def run(self):
        while not self.stop_event.is_set():
            try:
                s = serial.Serial()
                s.port, s.baudrate, s.timeout = self.port, 115200, 1
                s.dtr = False   # keep the Feather's reset lines released
                s.rts = False
                s.open()
            except serial.SerialException as e:
                self.last_problem = f"cannot open {self.port}: {e}"
                self.stop_event.wait(2)
                continue
            self.connected = True
            buf = b""
            try:
                while not self.stop_event.is_set():
                    chunk = s.readline()
                    if chunk:
                        buf += chunk
                        if buf.endswith(b"\n"):
                            self.handle_line(buf, time.time())
                            buf = b""
            except (serial.SerialException, OSError) as e:
                self.last_problem = f"disconnected: {e}"
            finally:
                self.connected = False
                s.close()
            self.stop_event.wait(2)

    def close(self):
        self.stop_event.set()
        self.join(timeout=5)
        self._f.close()


def brightness(rec):
    if rec["status"] != "OK" or not rec["full"]:
        return None
    return rec["full"] / (rec["gain_x"] * rec["integration_ms"] / 100.0)


def summarize_level(rows, sensor_id, level, attempt):
    """Stats for one sensor over one recording attempt."""
    rs = [r for r in rows if r["sensor_id"] == sensor_id and r["power_pct"] == level
          and r["phase"] == "recording" and r["attempt"] == attempt]
    ys = [brightness(r) for r in rs if brightness(r) is not None]
    n_below = sum(r["status"] == "BELOW_DETECTION" for r in rs)
    n_sat = sum(r["status"] == "SATURATED" for r in rs)
    n_err = sum(r["status"] == "ERROR" for r in rs)
    below = n_below > len(ys)
    med = None if below or not ys else statistics.median(ys)
    mean = statistics.fmean(ys) if ys else None
    sd = statistics.stdev(ys) if len(ys) > 1 else None
    luxes = [r["lux"] for r in rs if r["lux"] is not None]
    return {
        "sensor_id": sensor_id,
        "power_pct": level,
        "attempt": attempt,
        "start": rs[0]["start"].isoformat(timespec="milliseconds") if rs else "",
        "end": rs[-1]["start"].isoformat(timespec="milliseconds") if rs else "",
        "n": len(rs),
        "n_ok": len(ys),
        "n_below_detection": n_below,
        "n_saturated": n_sat,
        "n_error": n_err,
        "below_detection": below,
        "median_brightness": SD._r(med),
        "mean_brightness": SD._r(mean),
        "sd_brightness": SD._r(sd),
        "cv_pct": SD._r(100 * sd / mean) if (sd is not None and mean) else "",
        "mean_lux": SD._r(statistics.fmean(luxes)) if luxes else "",
        "settings": " ".join(sorted({f"{r['gain_x']}x/{r['integration_ms']}ms" for r in rs})),
        "_rows": rs,
    }


def check(summary, previous, record_s):
    """List of human-readable warnings for one sensor/level."""
    w = []
    if summary["n"] < record_s * 0.5:
        w.append(f"only {summary['n']} readings")
    if summary["n_saturated"]:
        w.append(f"{summary['n_saturated']} saturated readings (excluded)")
    if summary["n_error"]:
        w.append(f"{summary['n_error']} sensor errors")
    if summary["cv_pct"] != "" and summary["cv_pct"] > CV_WARN_PCT:
        w.append(f"unstable: CV {summary['cv_pct']:.3g}% (light still changing?)")
    if previous and summary["median_brightness"] != "" and previous["median_brightness"] != "":
        if summary["median_brightness"] >= previous["median_brightness"]:
            w.append(f"not dimmer than {previous['power_pct']}% "
                     f"({summary['median_brightness']:.4g} vs {previous['median_brightness']:.4g})")
    return w


def countdown(rec, label, seconds, sensors):
    end = time.time() + seconds
    while time.time() < end:
        parts = []
        with rec.lock:
            for sid in sensors:
                r = rec.latest.get(sid)
                if r:
                    b = brightness(r)
                    parts.append(f"{sid} {b:.4g}" if b is not None else f"{sid} {r['status']}")
        sys.stdout.write(f"\r  {label}: {end - time.time():4.0f} s left   {'  '.join(parts)}"
                         + " " * 10)
        sys.stdout.flush()
        time.sleep(0.5)
    sys.stdout.write("\r" + " " * 100 + "\r")


def ask(prompt, choices):
    while True:
        try:
            a = input(prompt).strip().lower()
        except EOFError:
            return "q"
        if a in choices:
            return a
        print(f"  Please type one of: {', '.join(repr(c) if c else 'Enter' for c in choices)}")


def write_outputs(out, rec, accepted, sensors):
    """accepted: {(sensor, level): summary}"""
    order = [s for s in accepted.values()]
    if not order:
        print("No levels recorded; nothing to summarize.")
        return
    cols = [k for k in order[0] if not k.startswith("_")] + ["relative_to_max"]
    rows = []
    for sid in sensors:
        mine = [s for (sd, _), s in accepted.items() if sd == sid]
        if not mine:
            continue
        top = max(mine, key=lambda s: s["power_pct"])
        ref = top["median_brightness"] or None
        for s in mine:
            s["relative_to_max"] = (SD._r(s["median_brightness"] / ref)
                                    if ref and s["median_brightness"] != "" else "")
            rows.append(s)
    with open(out / "led_manual_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    class Span:  # what SD.plot needs from a plateau
        def __init__(self, s):
            self.start = datetime.fromisoformat(s["start"]) if s["start"] else None
            self.end = datetime.fromisoformat(s["end"]) if s["end"] else None

    results = {}
    for sid in sensors:
        mine = [s for s in rows if s["sensor_id"] == sid]
        if not mine:
            continue
        readings = [SD.Reading(r["start"], brightness(r), r["status"], r["gain_x"],
                               r["integration_ms"], r["lux"])
                    for r in rec.rows if r["sensor_id"] == sid and r["status"] != "ERROR"]
        assigned = [(s["power_pct"], Span(s)) for s in mine if s["start"]]
        results[sid] = (readings, assigned, mine)
    if results:
        SD.plot(out / "led_manual.png", results, f"Manual LED calibration ({out.name})")


def main(argv=None):
    ap = argparse.ArgumentParser(description="Manual LED power vs brightness calibration.")
    ap.add_argument("--port", required=True)
    ap.add_argument("--sensors", help="Comma-separated sensor IDs to analyse (default: all)")
    ap.add_argument("--levels", default=",".join(map(str, DEFAULT_LEVELS)))
    ap.add_argument("--settle-s", type=float, default=5, help="Discarded time after Enter")
    ap.add_argument("--record-s", type=float, default=20, help="Recording time per level")
    ap.add_argument("--outdir", default=str(Path.home() / "Documents" / "staggeredsunset_data"))
    args = ap.parse_args(argv)

    levels = [float(x) if "." in x else int(x) for x in args.levels.split(",")]
    out = Path(args.outdir) / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_led_manual")
    out.mkdir(parents=True, exist_ok=False)
    if os.name == "nt":
        ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)  # make Ctrl-C work
        LG.keep_awake(True)

    rec = Recorder(args.port, out / "led_manual_raw.csv")
    rec.start()
    print(f"Saving to {out}\nConnecting to {args.port} ...")
    t_end = time.time() + 15
    while not rec.latest and time.time() < t_end:
        time.sleep(0.2)
    if not rec.latest:
        rec.close()
        sys.exit(f"No data from {args.port} after 15 s. {rec.last_problem} "
                 f"(Is light_logger.py still running on that port?)")
    sensors = args.sensors.split(",") if args.sensors else sorted(rec.latest)
    missing = [s for s in sensors if s not in rec.latest]
    if missing:
        print(f"WARNING: no readings yet from {missing}; available: {sorted(rec.latest)}")
    print(f"Analysing sensors: {', '.join(sensors)}   levels: {levels}")
    print(f"Per level: {args.settle_s:g} s settle (discarded) + {args.record_s:g} s recording.\n")

    accepted = {}
    previous = {}
    attempts = {}
    try:
        i = 0
        while i < len(levels):
            level = levels[i]
            rec.set_tag("", "waiting", 0)
            a = ask(f"[{i + 1}/{len(levels)}] Set LED to {level}% and press Enter "
                    f"(s = skip, q = finish): ", ("", "s", "q"))
            if a == "q":
                break
            if a == "s":
                i += 1
                continue
            attempts[level] = attempts.get(level, 0) + 1   # a redo gets a new number
            attempt = attempts[level]
            rec.set_tag(level, "settling", attempt)
            countdown(rec, f"{level}% settling", args.settle_s, sensors)
            rec.set_tag(level, "recording", attempt)
            countdown(rec, f"{level}% recording", args.record_s, sensors)
            rec.set_tag("", "waiting", 0)

            warnings, results = [], {}
            for sid in sensors:
                s = summarize_level(rec.rows, sid, level, attempt)
                results[sid] = s
                b = "below detection" if s["below_detection"] else (
                    f"{s['median_brightness']:.4g}" if s["median_brightness"] != "" else "no data")
                cv = f", CV {s['cv_pct']:.2g}%" if s["cv_pct"] != "" else ""
                print(f"  {level}%  {sid}: brightness {b} (n={s['n']}{cv}; {s['settings']})")
                warnings += [f"{sid}: {w}" for w in check(s, previous.get(sid), args.record_s)]
            if warnings:
                for w in warnings:
                    print(f"  WARNING {w}")
                if ask("  Enter = accept, r = redo this level: ", ("", "r")) == "r":
                    continue
            for sid, s in results.items():
                accepted[(sid, level)] = s
                previous[sid] = s
            i += 1
    except KeyboardInterrupt:
        print("\nStopped early; saving the levels completed so far.")
    finally:
        rec.close()
        if os.name == "nt":
            LG.keep_awake(False)

    write_outputs(out, rec, accepted, sensors)
    done = sorted({lv for (_, lv) in accepted}, reverse=True)
    print(f"\nRecorded levels: {done}\nSaved to {out}")


if __name__ == "__main__":
    main()
