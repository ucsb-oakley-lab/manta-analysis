"""Blob height over time for timestamped nights, with simulator moonrise and moonset.

Same plot as the notebook's "Plot nights with new fileformat (timestamps.)" cell,
packaged so the daily report can draw it for a single night.
"""
from __future__ import annotations

import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
from astral import Observer, moon

DEFAULT_SITE_TZ = "America/Panama"


def _settings(simulator_settings: pd.Series) -> tuple[ZoneInfo, str, ZoneInfo, str, Observer]:
    display_name = str(simulator_settings["display_timezone"])
    site_name = (
        str(simulator_settings["site_timezone"])
        if "site_timezone" in simulator_settings.index
        else DEFAULT_SITE_TZ
    )
    observer = Observer(
        latitude=float(simulator_settings["simulator_latitude"]),
        longitude=float(simulator_settings["simulator_longitude"]),
        elevation=0,
    )
    return ZoneInfo(display_name), display_name, ZoneInfo(site_name), site_name, observer


def _timestamp_from_video(value, display_tz: ZoneInfo):
    match = re.search(r"(20\d{6}T\d{6}Z)", Path(str(value)).name)
    if not match:
        return None
    utc_time = datetime.strptime(match.group(1), "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    return utc_time.astimezone(display_tz).replace(tzinfo=None)


def lunar_events(night: str, observer: Observer, site_tz: ZoneInfo) -> list[tuple[str, datetime]]:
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


def plot_blob_timeline(detections: pd.DataFrame, nights: list[str], simulator_settings: pd.Series):
    """Return a figure with one panel per night, or None if no night has timestamped rows."""
    display_tz, display_name, site_tz, site_name, observer = _settings(simulator_settings)
    df = detections.copy()
    df["night"] = df["night"].astype(str)
    df = df[df["night"].isin(nights)]
    df["clock_time"] = df["video"].map(lambda value: _timestamp_from_video(value, display_tz))
    df = df.dropna(subset=["clock_time"])
    if df.empty:
        return None
    df["clock_time"] = pd.to_datetime(df["clock_time"]) + pd.to_timedelta(df["time_sec"], unit="s")
    nights = sorted(df["night"].unique())

    plot_reference = datetime(2000, 1, 1, 18, 0)
    fig, axes = plt.subplots(len(nights), 1, sharex=True, figsize=(15, max(4, 3.5 * len(nights))))
    axes = [axes] if len(nights) == 1 else list(axes)
    for ax, night in zip(axes, nights):
        night_df = df[df["night"] == night]
        night_start = datetime.strptime(night, "%Y%m%d").replace(hour=18)
        plot_times = pd.Timestamp(plot_reference) + (night_df["clock_time"] - pd.Timestamp(night_start))
        sand = (
            night_df["classification"].eq("reflection_suspect")
            if "classification" in night_df.columns
            else pd.Series(False, index=night_df.index)
        )
        if (~sand).any():
            ax.scatter(plot_times[~sand], night_df.loc[~sand, "y_flipped"], s=8, color="blue",
                       alpha=0.7, label="blob height")
        if sand.any():
            ax.scatter(plot_times[sand], night_df.loc[sand, "y_flipped"], s=8, color="lightcoral",
                       alpha=0.7, label="sand blob height")
        for name, event_time in lunar_events(night, observer, site_tz):
            event_plot_time = pd.Timestamp(plot_reference) + (pd.Timestamp(event_time) - pd.Timestamp(night_start))
            ax.axvline(event_plot_time, color="purple", linestyle="--", linewidth=1.5,
                       label=f"{name} {event_time.strftime('%H:%M')}")
        ax.set_title(f"{night} (timestamped files)", loc="left")
        ax.set_ylabel("Height in aquarium view (pixels)")
        ax.set_ylim(0, 1080)
        ax.grid(True, alpha=0.25)
        ax.legend(loc="lower left")
    axes[-1].set_xlabel(f"Plot time ({display_name}; lunar event clock: {site_name}, unshifted)")
    axes[-1].set_xlim(plot_reference - timedelta(hours=2), plot_reference + timedelta(hours=12))
    axes[-1].xaxis.set_major_locator(mdates.HourLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    fig.suptitle("Detected blob positions — timestamped files", y=1.0)
    fig.tight_layout()
    return fig
