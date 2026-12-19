"""LED power % vs measured brightness, from a logged step-down ramp.

The LED controller steps through power levels on its own; light_logger.py records the
whole ramp. This script finds the plateau at each step, labels the plateaus in order
with the expected power levels, and writes a summary table and a figure.

Usage (from the repo root):
    python staggeredsunset/analysis/led_stepdown.py --session "<logger session folder>"
    python staggeredsunset/analysis/led_stepdown.py --session ... --levels 100,80,60,40,20,0

Outputs (default: <session>/led_stepdown/):
    led_stepdown_summary.csv   one row per sensor x power level
    led_stepdown.png           time series with detected plateaus + power-vs-brightness
    <box>_light.csv            copy of the raw recording, so the folder is self-contained

How plateaus are found
----------------------
Brightness is the full-spectrum count normalized to 1x gain and 100 ms,
full / (gain_x * integration_ms / 100), so readings from different auto-gain settings
are comparable. A plateau is a run of readings whose log-brightness stays within
--tol (default 0.02 decades, ~5%) of the run's recent median, lasting at least --min-s
seconds. Shorter runs (the moment of a step, auto-gain settling) are discarded.
BELOW_DETECTION readings form "dark" plateaus. The first plateau at the overall maximum
brightness is taken as the first level (so a dark lead-in before the ramp is ignored),
and the following plateaus are matched to the remaining levels in order. If there are
too few plateaus, or brightness does not decrease from one to the next, the script
stops and lists what it found instead of guessing.
"""

import argparse
import csv
import math
import shutil
import statistics
import sys
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DEFAULT_LEVELS = [100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 8, 6, 4, 2, 0]


@dataclass
class Reading:
    t: datetime
    y: float | None          # normalized brightness; None for BELOW_DETECTION
    status: str
    gain_x: int
    integration_ms: int
    lux: float | None

    @property
    def dark(self):
        return self.y is None

    @property
    def key(self):
        return None if self.dark else math.log10(self.y)


@dataclass
class Plateau:
    readings: list = field(default_factory=list)

    @property
    def dark(self):
        return self.readings[0].dark

    @property
    def start(self):
        return self.readings[0].t

    @property
    def end(self):
        return self.readings[-1].t

    @property
    def duration_s(self):
        return (self.end - self.start).total_seconds()

    @property
    def median_log(self):
        return None if self.dark else statistics.median(r.key for r in self.readings)

    @property
    def median(self):
        return None if self.dark else statistics.median(r.y for r in self.readings)


class StepdownError(Exception):
    pass


def load_readings(csv_path):
    """sensor_id -> list of Readings (OK and BELOW_DETECTION only), time-ordered.
    Also returns counts of skipped SATURATED/ERROR rows per sensor."""
    out, skipped = {}, {}
    with open(csv_path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            sid, status = row["sensor_id"], row["status"]
            if status not in ("OK", "BELOW_DETECTION"):
                skipped[sid] = skipped.get(sid, 0) + 1
                continue
            gain, itime = int(row["gain_x"]), int(row["integration_ms"])
            y = None
            if status == "OK":
                y = int(row["full"]) / (gain * itime / 100.0)
                if y <= 0:
                    y = None
            out.setdefault(sid, []).append(Reading(
                datetime.fromisoformat(row["timestamp"]), y, status, gain, itime,
                float(row["lux"]) if row["lux"] else None))
    for rs in out.values():
        rs.sort(key=lambda r: r.t)
    return out, skipped


def find_plateaus(readings, tol=0.02, min_s=5.0, ref_window=10):
    segments, cur = [], []
    for r in readings:
        if cur:
            recent = cur[-ref_window:]
            if r.dark or recent[0].dark:
                same = r.dark and recent[0].dark
            else:
                same = abs(r.key - statistics.median(x.key for x in recent)) <= tol
            if not same:
                segments.append(cur)
                cur = []
        cur.append(r)
    if cur:
        segments.append(cur)

    kept = [Plateau(s) for s in segments if (s[-1].t - s[0].t).total_seconds() >= min_s]
    merged = []
    for p in kept:  # rejoin a plateau that a brief spike split in two
        if merged and merged[-1].dark == p.dark and (
                p.dark or abs(merged[-1].median_log - p.median_log) <= tol):
            merged[-1].readings.extend(p.readings)
        else:
            merged.append(p)
    return merged


def describe(plateaus):
    lines = []
    for i, p in enumerate(plateaus):
        val = "below detection" if p.dark else f"{p.median:.4g}"
        lines.append(f"  #{i:2d}  {p.start:%H:%M:%S}-{p.end:%H:%M:%S}  "
                     f"{p.duration_s:6.1f} s  n={len(p.readings):4d}  brightness {val}")
    return "\n".join(lines)


def assign_levels(plateaus, levels, tol=0.02):
    """Match plateaus to power levels. Returns list of (level, plateau)."""
    lit = [p for p in plateaus if not p.dark]
    if not lit:
        raise StepdownError("no plateaus above the detection limit")
    top = max(p.median_log for p in lit)
    first = next(i for i, p in enumerate(plateaus)
                 if not p.dark and p.median_log >= top - tol)
    seq = plateaus[first:first + len(levels)]
    if len(seq) < len(levels):
        raise StepdownError(
            f"expected {len(levels)} steps starting at the brightest plateau but found "
            f"only {len(seq)}. Detected plateaus:\n{describe(plateaus)}")
    for (a, pa), (b, pb) in zip(zip(levels, seq), zip(levels[1:], seq[1:])):
        if pb.dark or pa.dark:
            if pa.dark and not pb.dark:
                raise StepdownError(f"{b}% is brighter than {a}% (below detection). "
                                    f"Detected plateaus:\n{describe(plateaus)}")
            continue
        if pb.median_log > pa.median_log + tol / 2:
            raise StepdownError(
                f"brightness at {b}% ({pb.median:.4g}) is not below {a}% ({pa.median:.4g}); "
                f"steps may be missing or extra. Detected plateaus:\n{describe(plateaus)}")
    return list(zip(levels, seq))


def summarize(sensor_id, assigned):
    ref = next((p.median for lvl, p in assigned if lvl == max(l for l, _ in assigned)), None)
    rows = []
    for level, p in assigned:
        ys = [r.y for r in p.readings if r.y is not None]
        luxes = [r.lux for r in p.readings if r.lux is not None]
        settings = sorted({f"{r.gain_x}x/{r.integration_ms}ms" for r in p.readings})
        mean = statistics.fmean(ys) if ys else None
        sd = statistics.stdev(ys) if len(ys) > 1 else None
        rows.append({
            "sensor_id": sensor_id,
            "power_pct": level,
            "start": p.start.isoformat(timespec="milliseconds"),
            "end": p.end.isoformat(timespec="milliseconds"),
            "duration_s": round(p.duration_s, 1),
            "n": len(p.readings),
            "below_detection": p.dark,
            "median_brightness": _r(p.median),
            "mean_brightness": _r(mean),
            "sd_brightness": _r(sd),
            "cv_pct": _r(100 * sd / mean) if sd is not None and mean else "",
            "relative_to_max": _r(p.median / ref) if (p.median is not None and ref) else "",
            "mean_lux": _r(statistics.fmean(luxes)) if luxes else "",
            "settings": " ".join(settings),
        })
    return rows


def _r(v, sig=5):
    return "" if v is None else float(f"{v:.{sig}g}")


def plot(path, results, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(12, 8))
    ax_t = fig.add_subplot(2, 1, 1)
    ax_lin = fig.add_subplot(2, 2, 3)
    ax_log = fig.add_subplot(2, 2, 4)
    colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]

    for i, (sid, (readings, assigned, rows)) in enumerate(sorted(results.items())):
        c = colors[i % len(colors)]
        lit = [r for r in readings if r.y is not None]
        ax_t.plot([r.t for r in lit], [r.y for r in lit], ".", ms=2, color=c, label=sid)
        for level, p in assigned:
            ax_t.axvspan(p.start, p.end, color=c, alpha=0.12, lw=0)
            if i == 0:
                ax_t.text(p.start, 0.97, f"{level}%", transform=ax_t.get_xaxis_transform(),
                          fontsize=7, ha="left", va="top")
        pts = [(row["power_pct"], row["relative_to_max"]) for row in rows
               if row["relative_to_max"] != ""]
        dark = [row["power_pct"] for row in rows if row["below_detection"]]
        ax_lin.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, ms=4, label=sid)
        ax_log.plot([p[0] for p in pts], [p[1] for p in pts], "o-", color=c, ms=4, label=sid)
        if dark:
            ax_lin.plot(dark, [0] * len(dark), "v", color=c, ms=7)

    ax_t.set_yscale("log")
    ax_t.set_ylabel("brightness (full counts @ 1x, 100 ms)")
    ax_t.set_title(title + "\nshaded = detected plateau, labelled with assigned power %",
                   fontsize=9, loc="left")
    ax_t.legend(fontsize=8, loc="upper right")
    ax_t.grid(True, which="both", alpha=0.3)

    ref_x = [x / 2 for x in range(1, 201)]
    for ax in (ax_lin, ax_log):
        ax.plot(ref_x, [x / 100 for x in ref_x], "--", color="gray", lw=0.8,
                label="proportional to power")
        ax.set_xlabel("LED power (%)")
        ax.set_ylabel("brightness relative to max")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(fontsize=8)
    ax_lin.set_title("linear (▼ = below detection)", fontsize=9)
    ax_log.set_yscale("log")
    ax_log.set_title("log scale (dim end)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description="LED power %% vs brightness from a step-down.")
    ap.add_argument("--session", required=True, help="Logger session folder")
    ap.add_argument("--box", help="Box ID (default: the only *_light.csv in the session)")
    ap.add_argument("--levels", default=",".join(map(str, DEFAULT_LEVELS)),
                    help="Power levels in ramp order (default: %(default)s)")
    ap.add_argument("--tol", type=float, default=0.02,
                    help="Plateau tolerance in log10 units (default 0.02 = ~5%%)")
    ap.add_argument("--min-s", type=float, default=5.0,
                    help="Minimum plateau duration in seconds (default 5)")
    ap.add_argument("--out", help="Output folder (default: <session>/led_stepdown)")
    args = ap.parse_args(argv)

    session = Path(args.session)
    csvs = sorted(session.glob(f"{args.box or '*'}_light.csv"))
    if len(csvs) != 1:
        sys.exit(f"Expected one light CSV in {session}, found {[c.name for c in csvs]}. "
                 f"Use --box.")
    levels = [float(x) if "." in x else int(x) for x in args.levels.split(",")]
    out = Path(args.out) if args.out else session / "led_stepdown"
    out.mkdir(parents=True, exist_ok=True)

    data, skipped = load_readings(csvs[0])
    results, failures = {}, []
    for sid, readings in sorted(data.items()):
        plateaus = find_plateaus(readings, args.tol, args.min_s)
        try:
            assigned = assign_levels(plateaus, levels, args.tol)
        except StepdownError as e:
            failures.append(f"{sid}: {e}")
            continue
        results[sid] = (readings, assigned, summarize(sid, assigned))
        print(f"{sid}: matched {len(levels)} levels "
              f"({skipped.get(sid, 0)} saturated/error readings skipped)")

    for f in failures:
        print(f"\nCOULD NOT ASSIGN LEVELS FOR {f}", file=sys.stderr)
    if not results:
        sys.exit(1)

    rows = [row for _, _, rs in results.values() for row in rs]
    with open(out / "led_stepdown_summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    shutil.copy2(csvs[0], out / csvs[0].name)
    plot(out / "led_stepdown.png", results, f"LED step-down, {csvs[0].stem} ({session.name})")

    print(f"\n{'sensor':<8}{'power %':>8}{'brightness':>13}{'rel. to max':>13}{'CV %':>7}"
          f"   settings")
    for row in rows:
        b = "below det." if row["below_detection"] else f"{row['median_brightness']:.4g}"
        rel = "" if row["relative_to_max"] == "" else f"{row['relative_to_max']:.4g}"
        cv = "" if row["cv_pct"] == "" else f"{row['cv_pct']:.2g}"
        print(f"{row['sensor_id']:<8}{row['power_pct']:>8}{b:>13}{rel:>13}{cv:>7}"
              f"   {row['settings']}")
    print(f"\nSaved to {out}")
    if failures:
        sys.exit(2)


if __name__ == "__main__":
    main()
