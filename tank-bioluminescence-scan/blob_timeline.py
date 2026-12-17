"""Blob height over one night, with simulator moonrise/moonset and the moon's phase.

The one place this plot is drawn: the notebook's "Plot nights with new fileformat
(timestamps.)" cell and the daily report (daily_report.py) both call
plot_night_timeline, so a change here shows up in both.

    detections = timestamped_detections(pd.read_csv(candidate_csv), simulator_settings)
    fig = plot_night_timeline(detections, "20261214", simulator_settings)
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from astral import Observer, moon

from moon_state import (
    SYNODIC_MONTH_DAYS,
    continuous_moon_phase_age,
    moon_illumination_fraction,
    moon_phase_name,
)

DEFAULT_SITE_TZ = "America/Panama"
PLOT_REFERENCE = datetime(2000, 1, 1, 18, 0)  # every night is drawn on this 16:00–06:00 axis


def site_timezone_name(simulator_settings: pd.Series) -> str:
    """The simulator's site time zone; older simulator logs have none and mean Panama."""
    if "site_timezone" in simulator_settings.index:
        return str(simulator_settings["site_timezone"])
    return DEFAULT_SITE_TZ


def _observer(simulator_settings: pd.Series) -> Observer:
    return Observer(
        latitude=float(simulator_settings["simulator_latitude"]),
        longitude=float(simulator_settings["simulator_longitude"]),
        elevation=0,
    )


def _timestamp_from_video(value, display_tz: ZoneInfo):
    match = re.search(r"(20\d{6}T\d{6}Z)", Path(str(value)).name)
    if not match:
        return None
    utc_time = datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    return utc_time.astimezone(display_tz).replace(tzinfo=None)


def timestamped_detections(detections: pd.DataFrame, simulator_settings: pd.Series) -> pd.DataFrame:
    """Rows from videos with a timestamp in their name, with a clock_time column (display time zone)."""
    display_tz = ZoneInfo(str(simulator_settings["display_timezone"]))
    df = detections.copy()
    df["clock_time"] = df["video"].map(lambda value: _timestamp_from_video(value, display_tz))
    df = df.dropna(subset=["clock_time"]).copy()
    df["clock_time"] = pd.to_datetime(df["clock_time"]) + pd.to_timedelta(df["time_sec"], unit="s")
    df["night"] = df["night"].astype(str)
    return df


def lunar_events(night: str, observer: Observer, site_tz: ZoneInfo) -> list[tuple[str, datetime]]:
    """Moonrise and moonset from 16:00 to 06:00 of the night, on the site's clock."""
    night_date = datetime.strptime(night, "%Y%m%d").date()
    night_start = datetime.combine(night_date, datetime.min.time()).replace(hour=18, tzinfo=site_tz)
    window_start = night_start - timedelta(hours=2)
    window_end = night_start + timedelta(hours=12)
    event_date = window_start.astimezone(timezone.utc).date() - timedelta(days=1)
    last_utc_date = window_end.astimezone(timezone.utc).date() + timedelta(days=1)
    events = []
    while event_date <= last_utc_date:
        moonrise_utc, moonset_utc = moon.riseset(event_date, observer)
        for name, event_utc in (("moonrise", moonrise_utc), ("moonset", moonset_utc)):
            if event_utc is None:
                continue
            clock = event_utc.astimezone(site_tz)
            if window_start <= clock <= window_end:
                events.append((name, clock.replace(tzinfo=None)))
        event_date += timedelta(days=1)
    return sorted(events, key=lambda item: item[1])


def draw_moon(ax, phase_age: float) -> None:
    """Moon disk lit as seen with waxing on the right; the terminator is a half-ellipse."""
    angle = 2 * np.pi * (phase_age % SYNODIC_MONTH_DAYS) / SYNODIC_MONTH_DAYS
    y = np.linspace(-1, 1, 201)
    half_width = np.sqrt(1 - y ** 2)
    terminator = np.cos(angle) * half_width
    if angle <= np.pi:  # waxing: lit from the terminator to the right limb
        lit_x = np.concatenate([half_width, terminator[::-1]])
    else:  # waning: lit from the left limb to the mirrored terminator
        lit_x = np.concatenate([-half_width, -terminator[::-1]])
    ax.add_patch(plt.Circle((0, 0), 1, color="#2b2f36"))
    ax.fill(lit_x, np.concatenate([y, y[::-1]]), color="#f4e9c1", linewidth=0)
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, edgecolor="#8a8f98", linewidth=0.8))
    ax.set_xlim(-1.08, 1.08)
    ax.set_ylim(-1.08, 1.08)
    ax.set_aspect("equal")
    ax.axis("off")


def plot_night_timeline(detections: pd.DataFrame, night: str, simulator_settings: pd.Series):
    """Figure of one night's blob heights; detections come from timestamped_detections.

    Nights without detections are drawn too, with a note, the lunar events and the moon.
    """
    display_name = str(simulator_settings["display_timezone"])
    site_name = site_timezone_name(simulator_settings)
    site_tz = ZoneInfo(site_name)
    night_df = detections[detections["night"].astype(str) == night]
    night_start = datetime.strptime(night, "%Y%m%d").replace(hour=18, minute=0, second=0, microsecond=0)
    # Phase at simulated midnight, on the same simulator clock as the moonrise/moonset lines.
    phase_age = continuous_moon_phase_age((night_start + timedelta(hours=6)).replace(tzinfo=site_tz))

    fig, ax = plt.subplots(figsize=(15, 4))
    plot_times = pd.Timestamp(PLOT_REFERENCE) + (pd.to_datetime(night_df["clock_time"]) - pd.Timestamp(night_start))
    sand_points = (
        night_df["classification"].eq("reflection_suspect")
        if "classification" in night_df.columns
        else pd.Series(False, index=night_df.index)
    )
    non_sand_points = ~sand_points
    if non_sand_points.any():
        ax.scatter(plot_times.loc[non_sand_points], night_df.loc[non_sand_points, "y_flipped"], s=8,
                   color="blue", alpha=0.7, label="blob height")
    if sand_points.any():
        ax.scatter(plot_times.loc[sand_points], night_df.loc[sand_points, "y_flipped"], s=8,
                   color="lightcoral", alpha=0.7, label="sand blob height")
    if night_df.empty:
        ax.text(0.5, 0.5, "No candidate detections", transform=ax.transAxes, ha="center", va="center",
                fontsize=13, color="#666666")
    for event_name, event_time in lunar_events(night, _observer(simulator_settings), site_tz):
        event_plot_time = pd.Timestamp(PLOT_REFERENCE) + (pd.Timestamp(event_time) - pd.Timestamp(night_start))
        ax.axvline(event_plot_time, color="purple", linestyle="--", linewidth=1.5,
                   label=f"{event_name} {event_time.strftime('%H:%M')}")
    ax.set_title(f"{night} — {len(night_df)} candidate detections", loc="left")
    ax.set_ylabel("Height in aquarium view (pixels)")
    ax.set_ylim(0, 1080)
    ax.set_xlim(PLOT_REFERENCE - timedelta(hours=2), PLOT_REFERENCE + timedelta(hours=12))
    ax.xaxis.set_major_locator(mdates.HourLocator(interval=2))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    ax.set_xlabel(f"Plot time ({display_name}; lunar event clock: {site_name}, unshifted)")
    ax.grid(True, alpha=0.25)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc="lower left")
    draw_moon(ax.inset_axes([0.955, 1.02, 0.045, 0.2]), phase_age)
    ax.text(0.95, 1.06, f"{moon_phase_name(phase_age).capitalize()}, {moon_illumination_fraction(phase_age):.0%} lit",
            transform=ax.transAxes, ha="right", va="bottom", fontsize=11)
    fig.tight_layout()
    return fig
