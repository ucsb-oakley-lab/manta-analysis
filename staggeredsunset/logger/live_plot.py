"""Live plot of the staggeredsunset light sensors, read from the logger's CSV files.

Run it alongside light_logger.py. It only reads the CSVs, so closing or crashing the
plot never affects logging.

Usage (from the repo root):
    python staggeredsunset/logger/live_plot.py                 # newest session
    python staggeredsunset/logger/live_plot.py --minutes 30
    python staggeredsunset/logger/live_plot.py --session "C:\\...\\20261214_195447"

What is plotted
---------------
y = full / (gain_x * integration_ms / 100): the full-spectrum count rescaled to what the
sensor would read at 1x gain and 100 ms. That puts readings taken at different auto-gain
settings on one comparable scale, spanning ~8 decades, so the axis is logarithmic.
Note these use the nominal gains (25x, 428x, 9876x), which vary a few percent per chip.

Markers:  ^  SATURATED  (true value is higher than plotted)
          v  BELOW_DETECTION (drawn at the detection limit for those settings: an upper bound)
          x  ERROR (drawn along the bottom edge)
"""

import argparse
import csv
import io
import sys
from collections import defaultdict, deque
from datetime import datetime, timedelta
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import matplotlib.dates as mdates

DEFAULT_OUTDIR = Path.home() / "Documents" / "staggeredsunset_data"
DARK_THRESHOLD_FALLBACK = 10


class CsvTail:
    """Incrementally reads new complete rows from a CSV that is still being written."""

    def __init__(self, path):
        self.path = path
        self.pos = 0
        self.header = None
        self.partial = ""

    def read_new(self):
        with open(self.path, "r", encoding="utf-8", newline="") as f:
            f.seek(self.pos)
            text = f.read()
            self.pos = f.tell()
        text = self.partial + text
        lines = text.split("\n")
        self.partial = lines.pop()  # incomplete last line (or "")
        if not lines:
            return []
        if self.header is None:
            self.header = next(csv.reader([lines.pop(0)]))
        return list(csv.DictReader(io.StringIO("\n".join(lines)), fieldnames=self.header))


def normalized(row):
    """(value, kind) for plotting, or None if the row cannot be placed."""
    gain = float(row["gain_x"])
    scale = gain * float(row["integration_ms"]) / 100.0
    status = row["status"]
    if status == "ERROR" or not row["full"]:
        return None, "ERROR"
    full = float(row["full"])
    if status == "BELOW_DETECTION":
        return max(full, DARK_THRESHOLD_FALLBACK) / scale, status
    return full / scale, status


def find_session(outdir):
    sessions = sorted(p for p in Path(outdir).iterdir() if p.is_dir())
    if not sessions:
        sys.exit(f"No session folders in {outdir}. Start light_logger.py first.")
    return sessions[-1]


def main():
    ap = argparse.ArgumentParser(description="Live plot of staggeredsunset light data.")
    ap.add_argument("--session", help="Session folder (default: newest under --outdir)")
    ap.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    ap.add_argument("--minutes", type=float, default=10, help="Time window shown")
    args = ap.parse_args()

    session = Path(args.session) if args.session else find_session(args.outdir)
    window = timedelta(minutes=args.minutes)
    tails = {}
    data = defaultdict(lambda: defaultdict(lambda: deque(maxlen=200000)))  # box -> sensor -> pts

    fig = plt.figure(figsize=(11, 6))
    fig.canvas.manager.set_window_title(f"staggeredsunset live - {session.name}")
    axes = {}
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    def update(_frame):
        for path in sorted(session.glob("*_light.csv")):
            if path not in tails:
                tails[path] = CsvTail(path)
            for row in tails[path].read_new():
                try:
                    t = datetime.fromisoformat(row["timestamp"])
                    y, kind = normalized(row)
                except (KeyError, ValueError, TypeError):
                    continue
                data[row["box_id"]][row["sensor_id"]].append((t, y, kind, row))

        boxes = sorted(data)
        if not boxes:
            return
        if sorted(axes) != boxes:
            fig.clear()
            axes.clear()
            for i, box in enumerate(boxes):
                axes[box] = fig.add_subplot(len(boxes), 1, i + 1)

        for box, ax in axes.items():
            ax.clear()
            sensors = data[box]
            latest = max(p[-1][0] for p in sensors.values() if p)
            t0 = latest - window
            ymin = None
            status_txt = []
            for i, sid in enumerate(sorted(sensors)):
                c = colors[i % len(colors)]
                pts = [p for p in sensors[sid] if p[0] >= t0]
                ok = [(t, y) for t, y, k, _ in pts if k == "OK"]
                if ok:
                    ax.plot([p[0] for p in ok], [p[1] for p in ok], "-", color=c, lw=1.2,
                            label=sid)
                for kind, marker in (("SATURATED", "^"), ("BELOW_DETECTION", "v")):
                    sel = [(t, y) for t, y, k, _ in pts if k == kind]
                    if sel:
                        ax.plot([p[0] for p in sel], [p[1] for p in sel], marker, color=c,
                                ms=5, ls="none")
                ys = [y for _, y, _, _ in pts if y]
                if ys:
                    ymin = min(ys) if ymin is None else min(ymin, min(ys))
                if pts:
                    _, y, kind, row = pts[-1]
                    val = f"{y:.3g}" if y else "-"
                    status_txt.append(f"{sid}: {val} {kind} ({row['gain_x']}x {row['integration_ms']} ms)")
            floor = (ymin or 1e-3) / 3
            for i, sid in enumerate(sorted(sensors)):
                errs = [t for t, _, k, _ in sensors[sid] if k == "ERROR" and t >= t0]
                if errs:
                    ax.plot(errs, [floor] * len(errs), "x", color=colors[i % len(colors)], ms=6)
            ax.set_yscale("log")
            ax.set_xlim(t0, latest)
            ax.set_ylabel("full counts @ 1x, 100 ms")
            ax.set_title(f"{box}    " + "    ".join(status_txt), fontsize=9, loc="left")
            ax.grid(True, which="both", alpha=0.3)
            ax.legend(loc="upper left", fontsize=8)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M:%S",
                                                              tz=latest.tzinfo))
        fig.suptitle("^ saturated (lower bound)   v below detection (upper bound)   x error",
                     fontsize=8, y=0.995)
        fig.tight_layout()

    anim = FuncAnimation(fig, update, interval=1000, cache_frame_data=False)  # noqa: F841
    update(0)
    plt.show()


if __name__ == "__main__":
    main()
