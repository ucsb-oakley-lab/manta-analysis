#!/usr/bin/env python3
"""Flag possible new artifacts, then measure full-rate brightness traces of candidate pulses.

This step runs after classification and after known artifact masks have been
applied.  It works one night at a time:

1. **Hotspot check.**  Candidate rows (``bottom_bioluminescence`` and
   ``uncertain``) are binned into small cells.  A cell whose 3x3 neighbourhood
   is lit for at least ``min_lit_sec`` seconds in one night is flagged as a
   possible new artifact.  Real activity so far is lit for under ~40 s per spot
   per night; the PVC pipe was lit for thousands of seconds.  Flagged spots are
   reported with a thumbnail and a suggested ``artifacts.json`` entry.  A spot
   that has been checked and is not an artifact can be listed in
   ``reviewed_hotspots.json`` so it is measured on the next run.

2. **Pulse traces.**  Candidate rows are merged into events (detections of
   one flash: same video, close in time and space; see
   ``classify_bioluminescence.assign_events``).  For every event outside an
   unreviewed hotspot, the video is read at full frame rate for a window around
   the event's brightest sample.  Per-frame brightness of a box covering the
   event's detections near the peak, and of the surrounding ring, is saved as a
   trace, so pulse measurements can be
   recomputed later without reopening the video.  Summary measurements are
   joined onto the night's classified CSV as ``pulse_*`` columns.

Traces and summaries are cached per night under ``<output>/pulse_detail``.  An
event is only read from video again when its peak sample, box or the method
version changes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np
import pandas as pd

from classify_bioluminescence import EVENT_MAX_BOX_GAP_PX, assign_events


# Bump TRACE_VERSION when the window or box changes (videos are read again).
# Bump METHOD_VERSION when only the pulse measurements change: they are
# recomputed from the saved traces without reading video.
TRACE_VERSION = 2  # 2: one trace per event, box covers the event
# Bump WINDOW_VERSION when the way events are cut into windows changes: nights
# run again, but a window whose peak and box are unchanged keeps its saved trace.
WINDOW_VERSION = 2  # 2: a window's box covers only detections next to its peak
METHOD_VERSION = 5  # 5: pulse_kind (pulse / steady_glow / no_pulse)
CANDIDATE_CLASSES = ("bottom_bioluminescence", "uncertain")
TRACK_KEY = ["track_id"]

HOTSPOT_CELL_PX = 24
HOTSPOT_MIN_LIT_SEC = 120.0
DEFAULT_SAMPLE_INTERVAL_SEC = 0.4
FRAME_WIDTH = 1920
FRAME_HEIGHT = 1080

WINDOW_PRE_SEC = 5.0
WINDOW_POST_SEC = 5.0
BOX_PAD_PX = 8
RING_PAD_PX = 32
BRIGHT_LEVEL = 150
SATURATED_LEVEL = 250
STEADY_GLOW_LEVEL = 200
SEQUENTIAL_READ_LIMIT_SEC = 3.0

SUMMARY_FIELDS = [
    "status",
    "hotspot_id",
    "baseline_pre",
    "baseline_post",
    "noise",
    "peak",
    "lift",
    "snr",
    "saturated_sec",
    "fwhm_sec",
    "rise_sec",
    "fall_sec",
    "active_sec",
    "count",
    "kind",
    "truncated",
    "bg_change",
    "method_version",
]
PULSE_COLUMNS = [f"pulse_{name}" for name in SUMMARY_FIELDS]
TRACE_FIELDS = ["track_id", "frame", "t_rel", "box_max", "box_mean", "bright_px", "ring_median"]
TIMESTAMP_RE = re.compile(r"(20\d{6}T\d{6}Z)")


# ---------------------------------------------------------------------------
# Paths and small helpers
# ---------------------------------------------------------------------------


def resolve_video_path(value: str, nas_root: Path | None) -> Path | None:
    """Return a readable path for a video recorded in a CSV.

    Early nights were scanned on a Mac, so their CSVs hold
    ``/Volumes/oakley_lab/...`` paths.  Those are mapped onto ``nas_root``.
    """
    path = Path(str(value))
    if path.is_file():
        return path
    if nas_root is None:
        return None
    text = str(value).replace("\\", "/")
    for prefix in ("/Volumes/oakley_lab", str(Path.home() / "labdata")):
        if text.startswith(prefix + "/"):
            candidate = Path(nas_root) / text[len(prefix) + 1 :]
            if candidate.is_file():
                return candidate
    return None


def atomic_write_csv(data: pd.DataFrame, output: Path, **kwargs: Any) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    suffix = ".tmp.gz" if output.suffix == ".gz" else ".tmp"
    try:
        with tempfile.NamedTemporaryFile(
            dir=output.parent, prefix=f".{output.name}.", suffix=suffix, delete=False
        ) as stream:
            temporary = Path(stream.name)
        data.to_csv(temporary, index=False, **kwargs)
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def sample_interval_sec(rows: pd.DataFrame) -> float:
    """Infer the scan's sampling interval from the spacing of sampled times."""
    diffs: list[np.ndarray] = []
    for _, group in rows.groupby("video"):
        times = np.unique(group["time_sec"].to_numpy(dtype=float))
        if len(times) > 1:
            diffs.append(np.diff(times))
    if not diffs:
        return DEFAULT_SAMPLE_INTERVAL_SEC
    values = np.concatenate(diffs)
    values = values[(values > 0.01) & (values <= 2.0)]
    if not len(values):
        return DEFAULT_SAMPLE_INTERVAL_SEC
    return float(np.round(np.percentile(values, 10), 3))


# ---------------------------------------------------------------------------
# Reviewed hotspots
# ---------------------------------------------------------------------------


def load_reviewed(path: Path | None) -> dict[str, dict[str, Any]]:
    if path is None or not Path(path).is_file():
        return {}
    with Path(path).open(encoding="utf-8") as stream:
        registry = json.load(stream)
    if not isinstance(registry, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return registry


def reviewed_for_night(registry: dict[str, dict[str, Any]], night: str) -> dict[str, dict[str, Any]]:
    return {
        name: entry
        for name, entry in registry.items()
        if str(night) in {str(value) for value in entry.get("nights", [])}
    }


def reviewed_digest(entries: dict[str, dict[str, Any]]) -> str:
    return hashlib.sha1(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def reviewed_name_at(entries: dict[str, dict[str, Any]], x: float, y: float) -> str:
    for name, entry in entries.items():
        x0, y0, x1, y1 = (float(value) for value in entry["roi"])
        if x0 <= x <= x1 and y0 <= y <= y1:
            return name
    return ""


# ---------------------------------------------------------------------------
# Hotspot check
# ---------------------------------------------------------------------------


def _connected_cells(cells: set[tuple[int, int]]) -> list[set[tuple[int, int]]]:
    remaining = set(cells)
    components: list[set[tuple[int, int]]] = []
    while remaining:
        stack = [remaining.pop()]
        component = set(stack)
        while stack:
            cx, cy = stack.pop()
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    neighbour = (cx + dx, cy + dy)
                    if neighbour in remaining:
                        remaining.remove(neighbour)
                        component.add(neighbour)
                        stack.append(neighbour)
        components.append(component)
    return components


def find_hotspots(
    candidates: pd.DataFrame,
    night: str,
    reviewed: dict[str, dict[str, Any]] | None = None,
    *,
    cell_px: int = HOTSPOT_CELL_PX,
    min_lit_sec: float = HOTSPOT_MIN_LIT_SEC,
    interval_sec: float | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Find spots lit for a long time in one night.

    Returns one row per hotspot and a Series, aligned with ``candidates``,
    giving each row's hotspot id ("" when it is not in a hotspot).
    """
    columns = [
        "night", "hotspot_id", "x0", "y0", "x1", "y1", "lit_sec", "videos",
        "candidate_rows", "first_time", "last_time", "peak_video", "peak_frame",
        "peak_time_sec", "peak_x", "peak_y", "reviewed_as",
    ]
    membership = pd.Series("", index=candidates.index, dtype=object)
    if candidates.empty:
        return pd.DataFrame(columns=columns), membership
    reviewed = reviewed or {}
    interval = interval_sec or sample_interval_sec(candidates)

    cx = (candidates["x"].to_numpy(dtype=float) // cell_px).astype(int)
    cy = (candidates["y"].to_numpy(dtype=float) // cell_px).astype(int)
    samples = pd.DataFrame(
        {"cx": cx, "cy": cy, "video": candidates["video"].astype(str).to_numpy(),
         "frame": candidates["frame"].to_numpy()}
    )
    spread = pd.concat(
        [samples.assign(cx=samples.cx + dx, cy=samples.cy + dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)],
        ignore_index=True,
    ).drop_duplicates()
    lit = spread.groupby(["cx", "cy"]).size() * interval
    hot_cells = {(int(x), int(y)) for (x, y), value in lit.items() if value >= min_lit_sec}
    if not hot_cells:
        return pd.DataFrame(columns=columns), membership

    row_cells = list(zip(cx.tolist(), cy.tolist()))
    hotspots: list[dict[str, Any]] = []
    for number, component in enumerate(
        sorted(_connected_cells(hot_cells), key=lambda cells: min(cells)), start=1
    ):
        region = {(x + dx, y + dy) for x, y in component for dx in (-1, 0, 1) for dy in (-1, 0, 1)}
        in_region = np.fromiter((cell in region for cell in row_cells), dtype=bool, count=len(row_cells))
        rows = candidates[in_region]
        if rows.empty:
            continue
        x0 = int(max(0, rows["bbox_x"].min() - 10))
        y0 = int(max(0, rows["bbox_y"].min() - 10))
        x1 = int(min(FRAME_WIDTH, (rows["bbox_x"] + rows["bbox_width"]).max() + 10))
        y1 = int(min(FRAME_HEIGHT, (rows["bbox_y"] + rows["bbox_height"]).max() + 10))
        peak = rows.sort_values(["mean_intensity", "area"], ascending=False).iloc[0]
        time_column = "inferred_simulator_time" if "inferred_simulator_time" in rows else None
        times = pd.to_datetime(rows[time_column], errors="coerce").dropna() if time_column else pd.Series([], dtype="datetime64[ns]")
        hotspot_id = f"{night}_hotspot{number}"
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        hotspots.append(
            {
                "night": str(night),
                "hotspot_id": hotspot_id,
                "x0": x0, "y0": y0, "x1": x1, "y1": y1,
                "lit_sec": round(float(rows[["video", "frame"]].drop_duplicates().shape[0] * interval), 1),
                "videos": int(rows["video"].nunique()),
                "candidate_rows": int(len(rows)),
                "first_time": str(times.min()) if len(times) else "",
                "last_time": str(times.max()) if len(times) else "",
                "peak_video": str(peak["video"]),
                "peak_frame": int(peak["frame"]),
                "peak_time_sec": float(peak["time_sec"]),
                "peak_x": int(round(float(peak["x"]))),
                "peak_y": int(round(float(peak["y"]))),
                "reviewed_as": reviewed_name_at(reviewed, center_x, center_y),
            }
        )
        membership.loc[rows.index] = hotspot_id
    return pd.DataFrame(hotspots, columns=columns), membership


def suggested_artifact_entry(hotspot: pd.Series) -> dict[str, Any]:
    """A starting ``artifacts.json`` entry for a flagged hotspot (check before use)."""
    video = Path(str(hotspot["peak_video"]))
    reference = f"{video.parent.name}/{video.name}"
    return {
        "note": f"Flagged automatically on {hotspot['night']}: lit {hotspot['lit_sec']} s. Describe what it is.",
        "nights": [str(hotspot["night"])],
        "reference_video": reference,
        "reference_time_sec": round(float(hotspot["peak_time_sec"]), 3),
        "roi": [int(hotspot["x0"]), int(hotspot["y0"]), int(hotspot["x1"]), int(hotspot["y1"])],
        "threshold_percentile": 98.0,
        "seed_points": [[int(hotspot["peak_x"]), int(hotspot["peak_y"])]],
        "seed_radius": 12,
        "dilation_pixels": 12,
    }


def write_hotspot_thumbnail(hotspot: pd.Series, video: Path, output: Path) -> bool:
    capture = cv2.VideoCapture(str(video))
    try:
        capture.set(cv2.CAP_PROP_POS_FRAMES, int(hotspot["peak_frame"]))
        ok, frame = capture.read()
    finally:
        capture.release()
    if not ok:
        return False
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (int(hotspot[name]) for name in ("x0", "y0", "x1", "y1"))
    annotated = frame.copy()
    cv2.rectangle(annotated, (x0, y0), (min(width - 1, x1), min(height - 1, y1)), (0, 0, 255), 3)
    scale = 960 / width
    small = cv2.resize(annotated, (960, int(round(height * scale))), interpolation=cv2.INTER_AREA)
    pad = 40
    zx0, zy0 = max(0, x0 - pad), max(0, y0 - pad)
    zx1, zy1 = min(width, x1 + pad), min(height, y1 + pad)
    crop = frame[zy0:zy1, zx0:zx1]
    if crop.size:
        zoom = min(4.0, 300 / max(crop.shape[:2]))
        crop = cv2.resize(crop, None, fx=zoom, fy=zoom, interpolation=cv2.INTER_NEAREST)
        crop = crop[: small.shape[0], : small.shape[1]]
        small[: crop.shape[0], : crop.shape[1]] = crop
        cv2.rectangle(small, (0, 0), (crop.shape[1] - 1, crop.shape[0] - 1), (0, 255, 255), 2)
    label = f"{hotspot['hotspot_id']}  lit {hotspot['lit_sec']} s"
    cv2.putText(small, label, (10, small.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    output.parent.mkdir(parents=True, exist_ok=True)
    return bool(cv2.imwrite(str(output), small))


# ---------------------------------------------------------------------------
# Tracks and trace measurement
# ---------------------------------------------------------------------------


def candidate_tracks(candidates: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """One row per trace window to measure, and each candidate row's window.

    An event is measured in the window around its brightest sample.  An event
    that lasts longer than the window, or wanders away from its peak, gets more
    windows: a window covers the rows within the time window whose boxes are
    within ``EVENT_MAX_BOX_GAP_PX`` of the peak's box, and the brightest row not
    yet covered starts the next one, until every row is covered.  The
    first window's ``track_id`` is the ``event_id``; later ones add ``_w2``,
    ``_w3``...  The box covers every detection the window covers, so a blob that
    grows or drifts during the flash stays inside it.
    """
    columns = ["video", "event_id", "track_id", "track_rows", "peak_index", "peak_frame",
               "peak_time_sec", "peak_x", "peak_y", "box_x0", "box_y0", "box_x1", "box_y1"]
    row_track = pd.Series(np.nan, index=candidates.index, dtype=object)
    if candidates.empty:
        return pd.DataFrame(columns=columns), row_track
    ordered = candidates.sort_values(["mean_intensity", "area", "frame"], ascending=[False, False, True])
    records = []
    for event, group in ordered.groupby("event_id", sort=False):
        remaining = group
        window = 0
        while len(remaining):
            window += 1
            peak = remaining.iloc[0]
            offset = remaining["time_sec"] - peak["time_sec"]
            # Only detections next to the peak's box share its window and box: a long
            # event can wander, and one large box would always hold a bright pixel.
            gap_x = np.maximum(0.0, np.maximum(remaining["bbox_x"], peak["bbox_x"])
                               - np.minimum(remaining["bbox_x"] + remaining["bbox_width"], peak["bbox_x"] + peak["bbox_width"]))
            gap_y = np.maximum(0.0, np.maximum(remaining["bbox_y"], peak["bbox_y"])
                               - np.minimum(remaining["bbox_y"] + remaining["bbox_height"], peak["bbox_y"] + peak["bbox_height"]))
            near = remaining[(offset >= -WINDOW_PRE_SEC) & (offset <= WINDOW_POST_SEC)
                             & (np.maximum(gap_x, gap_y) <= EVENT_MAX_BOX_GAP_PX)]
            remaining = remaining.drop(index=near.index)
            name = str(event) if window == 1 else f"{event}_w{window}"
            row_track.loc[near.index] = name
            records.append({
                "video": str(peak["video"]),
                "event_id": str(event),
                "track_id": name,
                "track_rows": len(near),
                "peak_index": near.index[0],
                "peak_frame": int(peak["frame"]),
                "peak_time_sec": float(peak["time_sec"]),
                "peak_x": int(round(float(peak["x"]))),
                "peak_y": int(round(float(peak["y"]))),
                "box_x0": int(np.floor(near["bbox_x"].astype(float).min())) - BOX_PAD_PX,
                "box_y0": int(np.floor(near["bbox_y"].astype(float).min())) - BOX_PAD_PX,
                "box_x1": int(round(float((near["bbox_x"] + near["bbox_width"]).max()))) + BOX_PAD_PX,
                "box_y1": int(round(float((near["bbox_y"] + near["bbox_height"]).max()))) + BOX_PAD_PX,
            })
    tracks = pd.DataFrame.from_records(records, columns=columns)
    return tracks.sort_values(["video", "peak_frame"]).reset_index(drop=True), row_track


def _measure_frame(gray: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float, int, float]:
    height, width = gray.shape
    x0, y0, x1, y1 = box
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(width, x1), min(height, y1)
    inner = gray[y0:y1, x0:x1]
    ox0, oy0 = max(0, x0 - RING_PAD_PX), max(0, y0 - RING_PAD_PX)
    ox1, oy1 = min(width, x1 + RING_PAD_PX), min(height, y1 + RING_PAD_PX)
    outer = gray[oy0:oy1, ox0:ox1]
    ring_mask = np.ones(outer.shape, dtype=bool)
    ring_mask[y0 - oy0 : y1 - oy0, x0 - ox0 : x1 - ox0] = False
    ring = outer[ring_mask]
    return (
        float(inner.max()) if inner.size else np.nan,
        float(inner.mean()) if inner.size else np.nan,
        int((inner >= BRIGHT_LEVEL).sum()),
        float(np.median(ring)) if ring.size else np.nan,
    )


class VideoReader:
    """Read windows from one video, reading forward instead of seeking when close."""

    def __init__(self, path: Path):
        self.capture = cv2.VideoCapture(str(path))
        if not self.capture.isOpened():
            raise OSError(f"Could not open {path}")
        self.fps = float(self.capture.get(cv2.CAP_PROP_FPS)) or 30.0
        self.frame_count = int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.position = 0

    def frames(self, start: int, stop: int):
        if not (self.position <= start <= self.position + SEQUENTIAL_READ_LIMIT_SEC * self.fps):
            self.capture.set(cv2.CAP_PROP_POS_FRAMES, start)
            self.position = start
        while self.position < start:
            if not self.capture.grab():
                return
            self.position += 1
        while self.position < stop:
            ok, frame = self.capture.read()
            if not ok:
                return
            yield self.position, cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            self.position += 1

    def close(self) -> None:
        self.capture.release()


def measure_track(reader: VideoReader, track: pd.Series) -> tuple[pd.DataFrame, bool]:
    """Read the window around a track's peak. Returns the trace and whether the window was clipped."""
    fps = reader.fps
    peak = int(track["peak_frame"])
    start = peak - int(round(WINDOW_PRE_SEC * fps))
    stop = peak + int(round(WINDOW_POST_SEC * fps)) + 1
    clipped = start < 0 or (reader.frame_count > 0 and stop > reader.frame_count)
    start = max(0, start)
    if reader.frame_count > 0:
        stop = min(stop, reader.frame_count)
    box = (int(track["box_x0"]), int(track["box_y0"]), int(track["box_x1"]), int(track["box_y1"]))
    records = []
    for frame_number, gray in reader.frames(start, stop):
        box_max, box_mean, bright_px, ring_median = _measure_frame(gray, box)
        records.append(
            (track["track_id"], frame_number, round((frame_number - peak) / fps, 4),
             box_max, round(box_mean, 2), bright_px, ring_median)
        )
    trace = pd.DataFrame.from_records(records, columns=TRACE_FIELDS)
    if len(trace) < stop - start:
        clipped = True
    return trace, clipped


def _runs(mask: np.ndarray, max_gap: int = 2) -> list[tuple[int, int]]:
    """Contiguous True runs as (start, end) inclusive, bridging gaps up to ``max_gap`` frames."""
    runs: list[list[int]] = []
    for index in np.flatnonzero(mask):
        if runs and index - runs[-1][1] <= max_gap + 1:
            runs[-1][1] = int(index)
        else:
            runs.append([int(index), int(index)])
    return [(start, end) for start, end in runs]


def summarize_trace(trace: pd.DataFrame, fps: float, clipped: bool) -> dict[str, Any]:
    """Pulse measurements from one trace (method version ``METHOD_VERSION``).

    ``truncated`` describes the measured (brightest) pulse only: it is True when
    that pulse is still above its own background at an edge of the window, which
    includes an edge cut short by the start or end of the video (``clipped``).
    A spot that is bright for the whole window, or another pulse at the edge,
    does not make it True.
    """
    result: dict[str, Any] = {name: np.nan for name in SUMMARY_FIELDS}
    result.update(status="measured", hotspot_id="", truncated=False, method_version=METHOD_VERSION)
    if trace.empty:
        result["status"] = "read_error"
        return result
    values = trace["box_max"].to_numpy(dtype=float)
    t_rel = trace["t_rel"].to_numpy(dtype=float)
    smooth = pd.Series(values).rolling(3, center=True, min_periods=1).median().to_numpy()

    pre = values[t_rel < -1.0]
    post = values[t_rel > 3.0]
    # The background is the darker of the before and after segments: either one
    # can contain an earlier or longer glow.
    segments = [segment for segment in (pre, post) if len(segment) >= 15]
    reference = min(segments, key=np.median) if segments else values
    baseline = float(np.median(reference))
    noise = float(1.4826 * np.median(np.abs(reference - np.median(reference)))) if len(reference) else 0.0
    peak_index = int(np.argmax(values))
    peak = float(values[peak_index])
    lift = peak - baseline
    ring = trace["ring_median"].to_numpy(dtype=float)
    result.update(
        baseline_pre=round(float(np.median(pre)), 1) if len(pre) else np.nan,
        baseline_post=round(float(np.median(post)), 1) if len(post) else np.nan,
        noise=round(noise, 1),
        peak=peak,
        lift=round(lift, 1),
        snr=round(lift / max(noise, 1.0), 1),
        saturated_sec=round(float((values >= SATURATED_LEVEL).sum()) / fps, 3),
        bg_change=round(float(np.nanmax(ring) - np.nanmedian(ring)), 1) if np.isfinite(ring).any() else np.nan,
    )
    if lift < max(20.0, 3.0 * noise):
        result["count"] = 0
        # Lit for the whole window, not a flash: the box is bright before and after the peak.
        steady = len(pre) and len(post) and min(np.median(pre), np.median(post)) >= STEADY_GLOW_LEVEL
        result["kind"] = "steady_glow" if steady else "no_pulse"
        return result
    result["kind"] = "pulse"

    half = baseline + 0.5 * lift
    runs = [(start, end) for start, end in _runs(smooth >= half) if end - start + 1 >= 3]
    result["count"] = len(runs)
    peak_run = next(((start, end) for start, end in runs if start <= peak_index <= end), None)
    if peak_run is None:
        peak_run = max(runs, key=lambda run: values[run[0] : run[1] + 1].max()) if runs else (peak_index, peak_index)
    result["fwhm_sec"] = round((peak_run[1] - peak_run[0] + 1) / fps, 3)

    low = max(baseline + 0.1 * lift, baseline + 3.0 * noise)
    high = baseline + 0.9 * lift
    start = peak_index
    while start > 0 and smooth[start - 1] > low:
        start -= 1
    end = peak_index
    while end < len(smooth) - 1 and smooth[end + 1] > low:
        end += 1
    segment = np.arange(start, end + 1)
    above_high = segment[smooth[segment] >= high]
    if len(above_high):
        result["rise_sec"] = round((above_high[0] - start) / fps, 3)
        result["fall_sec"] = round((end - above_high[-1]) / fps, 3)
    result["active_sec"] = round((end - start + 1) / fps, 3)
    if start == 0 or end == len(smooth) - 1:
        result["truncated"] = True  # the measured pulse runs past the window
    return result


# ---------------------------------------------------------------------------
# One night
# ---------------------------------------------------------------------------


@dataclass
class NightReport:
    night: str
    status: str
    tracks: int = 0
    measured: int = 0
    cached: int = 0
    skipped_hotspot: int = 0
    missing_video: int = 0
    seconds: float = 0.0
    wrote_csv: bool = False
    hotspots: pd.DataFrame = field(default_factory=pd.DataFrame)
    thumbnails: dict[str, Path] = field(default_factory=dict)
    suggestions: dict[str, dict[str, Any]] = field(default_factory=dict)

    def describe(self) -> str:
        if self.status == "up_to_date":
            return f"{self.night}: pulse detail up to date"
        lines = [
            f"{self.night}: {self.tracks} candidate events; measured {self.measured}, reused {self.cached}, "
            f"skipped in flagged spots {self.skipped_hotspot}, video missing {self.missing_video} "
            f"({self.seconds:.0f} s)"
        ]
        for _, spot in self.hotspots.iterrows():
            if spot["reviewed_as"]:
                lines.append(
                    f"  {spot['hotspot_id']} lit {spot['lit_sec']} s: reviewed as '{spot['reviewed_as']}', measured"
                )
                continue
            when = f", {spot['first_time'][11:16]}-{spot['last_time'][11:16]}" if spot["first_time"] else ""
            lines.append(
                f"  ** POSSIBLE NEW ARTIFACT {spot['hotspot_id']}: x {spot['x0']}-{spot['x1']}, "
                f"y {spot['y0']}-{spot['y1']}, lit {spot['lit_sec']} s in {spot['videos']} video(s){when}; "
                f"{spot['candidate_rows']} candidate rows not detailed"
            )
            if spot["hotspot_id"] in self.thumbnails:
                lines.append(f"     thumbnail: {self.thumbnails[spot['hotspot_id']]}")
        return "\n".join(lines)


def night_paths(detail_dir: Path, night: str) -> dict[str, Path]:
    return {
        "summary": detail_dir / f"{night}_pulse_summary.csv",
        "traces": detail_dir / f"{night}_pulse_traces.csv.gz",
        "hotspots": detail_dir / f"{night}_hotspots.csv",
        "state": detail_dir / f"{night}_state.json",
    }


def _state(classified_csv: Path, digest: str) -> dict[str, Any]:
    stat = classified_csv.stat()
    return {
        "method_version": METHOD_VERSION,
        "trace_version": TRACE_VERSION,
        "window_version": WINDOW_VERSION,
        "hotspot_cell_px": HOTSPOT_CELL_PX,
        "hotspot_min_lit_sec": HOTSPOT_MIN_LIT_SEC,
        "classified_mtime_ns": stat.st_mtime_ns,
        "classified_size": stat.st_size,
        "reviewed_digest": digest,
    }


def is_up_to_date(classified_csv: Path, state_path: Path, digest: str) -> bool:
    if not state_path.is_file():
        return False
    try:
        stored = json.loads(state_path.read_text())
    except (OSError, json.JSONDecodeError):
        return False
    return stored == _state(classified_csv, digest)


def detail_night(
    night: str,
    classified_csv: Path,
    detail_dir: Path,
    *,
    nas_root: Path | None,
    reviewed: dict[str, dict[str, Any]] | None = None,
    force: bool = False,
    write: bool = True,
    progress: Callable[[str], None] | None = None,
) -> NightReport:
    """Run the hotspot check and pulse measurements for one night.

    With ``write=False`` nothing is written: the report still lists hotspots and
    track counts, but no video is read.
    """
    started = time.monotonic()
    night = str(night)
    reviewed = reviewed_for_night(reviewed or {}, night)
    digest = reviewed_digest(reviewed)
    paths = night_paths(detail_dir, night)
    if write and not force and is_up_to_date(classified_csv, paths["state"], digest):
        return NightReport(night, "up_to_date")

    data = pd.read_csv(classified_csv, low_memory=False)
    # Every pulse_* column belongs to this step; drop old ones so renamed fields do not linger.
    data = data.drop(columns=[column for column in data.columns if str(column).startswith("pulse_")])
    candidate_mask = data["classification"].isin(CANDIDATE_CLASSES)
    # Regroup events here: artifact masks applied after classification can remove rows.
    data = assign_events(data, candidate_mask)
    candidates = data[candidate_mask]
    hotspots, membership = find_hotspots(candidates, night, reviewed)
    tracks, row_track = candidate_tracks(candidates)
    data["pulse_window_id"] = row_track.reindex(data.index)
    tracks["hotspot_id"] = membership.reindex(tracks["peak_index"]).fillna("").to_numpy()
    unreviewed = set(hotspots.loc[hotspots["reviewed_as"].eq(""), "hotspot_id"]) if len(hotspots) else set()
    tracks["skip"] = tracks["hotspot_id"].isin(unreviewed)

    report = NightReport(night, "done", tracks=len(tracks), hotspots=hotspots)
    report.skipped_hotspot = int(tracks["skip"].sum())
    for _, spot in hotspots[hotspots["reviewed_as"].eq("")].iterrows() if len(hotspots) else []:
        report.suggestions[spot["hotspot_id"]] = suggested_artifact_entry(spot)
    if not write:
        report.status = "dry_run"
        report.seconds = time.monotonic() - started
        return report

    detail_dir.mkdir(parents=True, exist_ok=True)
    cache = pd.read_csv(paths["summary"]) if paths["summary"].is_file() else pd.DataFrame()
    cached_traces = pd.read_csv(paths["traces"]) if paths["traces"].is_file() else pd.DataFrame(columns=TRACE_FIELDS)
    reuse_columns = ["track_id", "peak_frame", "box_x0", "box_y0", "box_x1", "box_y1"]
    reusable_ids: set[str] = set()
    if {"trace_version", "fps", "window_clipped", "status"} <= set(cache.columns):
        cache = cache[cache["trace_version"].eq(TRACE_VERSION) & cache["status"].isin(["measured", "read_error"])]
        cache = cache[cache["track_id"].isin(set(cached_traces["track_id"]))]
        cache = tracks[reuse_columns].merge(
            cache[[*reuse_columns, "fps", "window_clipped"]], on=reuse_columns, how="inner"
        )
        reusable_ids = set(cache["track_id"])
    traces_by_id = {key: group for key, group in cached_traces[cached_traces["track_id"].isin(reusable_ids)].groupby("track_id")}

    def entry(track: pd.Series, **values: Any) -> dict[str, Any]:
        return {**track[reuse_columns].to_dict(), "trace_version": TRACE_VERSION, **values}

    summaries: list[dict[str, Any]] = []
    new_traces: list[pd.DataFrame] = [traces_by_id[key] for key in sorted(reusable_ids)]
    for _, track in cache.iterrows() if reusable_ids else []:
        # Pulse measurements are always recomputed from the saved trace.
        trace = traces_by_id[track["track_id"]]
        clipped = bool(track["window_clipped"])
        summaries.append(entry(track, **summarize_trace(trace, float(track["fps"]), clipped),
                               fps=track["fps"], window_clipped=clipped))
    to_measure = tracks[~tracks["skip"] & ~tracks["track_id"].isin(reusable_ids)]
    for video_value, group in to_measure.groupby("video", sort=False):
        video = resolve_video_path(video_value, nas_root)
        if video is None:
            for _, track in group.iterrows():
                summaries.append(entry(track, status="video_missing"))
            report.missing_video += len(group)
            continue
        reader = VideoReader(video)
        try:
            for _, track in group.sort_values("peak_frame").iterrows():
                trace, clipped = measure_track(reader, track)
                summaries.append(entry(track, **summarize_trace(trace, reader.fps, clipped),
                                       fps=reader.fps, window_clipped=clipped))
                new_traces.append(trace)
                report.measured += 1
                if progress and report.measured % 25 == 0:
                    progress(f"{night}: measured {report.measured} of {len(to_measure)} events")
        finally:
            reader.close()
    for _, track in tracks[tracks["skip"]].iterrows():
        summaries.append(entry(track, status="skipped_hotspot"))
    report.cached = len(reusable_ids)

    summary = pd.DataFrame(summaries, columns=[*reuse_columns, "trace_version", "fps", "window_clipped", *SUMMARY_FIELDS])
    summary["method_version"] = METHOD_VERSION
    summary = tracks[["video", "event_id", "track_id", "track_rows", "peak_time_sec", "hotspot_id"]].merge(
        summary.drop(columns=["hotspot_id"]), on="track_id", how="left"
    )
    summary["hotspot_id"] = summary["hotspot_id"].fillna("")
    kept_ids = set(summary.loc[summary["status"].isin(["measured", "read_error"]), "track_id"])
    traces = pd.concat([trace for trace in new_traces if not trace.empty], ignore_index=True) if new_traces else pd.DataFrame(columns=TRACE_FIELDS)
    traces = traces[traces["track_id"].isin(kept_ids)] if not traces.empty else pd.DataFrame(columns=TRACE_FIELDS)

    joined = summary[[*TRACK_KEY, *SUMMARY_FIELDS]].rename(columns=dict(zip(SUMMARY_FIELDS, PULSE_COLUMNS)))
    left = data.assign(track_id=data["pulse_window_id"].fillna("").astype(str))
    merged = left.merge(joined.astype({"track_id": str}), on=TRACK_KEY, how="left").drop(columns=["track_id"])
    merged[PULSE_COLUMNS] = merged[PULSE_COLUMNS].astype(object).where(
        pd.Series(candidate_mask.to_numpy(), index=merged.index), axis=0
    )
    merged.index = data.index

    atomic_write_csv(summary, paths["summary"])
    atomic_write_csv(traces, paths["traces"], compression="gzip")
    atomic_write_csv(hotspots, paths["hotspots"])
    atomic_write_csv(merged, classified_csv)
    report.wrote_csv = True
    for _, spot in hotspots[hotspots["reviewed_as"].eq("")].iterrows() if len(hotspots) else []:
        video = resolve_video_path(spot["peak_video"], nas_root)
        thumbnail = detail_dir / f"{spot['hotspot_id']}.jpg"
        if video is not None and write_hotspot_thumbnail(spot, video, thumbnail):
            report.thumbnails[spot["hotspot_id"]] = thumbnail
    paths["state"].write_text(json.dumps(_state(classified_csv, digest), indent=2))
    report.seconds = time.monotonic() - started
    return report


def run_pulse_detail(
    output_dir: Path,
    reviewed_path: Path | None,
    nas_root: Path | None,
    *,
    nights: set[str] | None = None,
    redo_nights: set[str] | frozenset[str] = frozenset(),
    progress: Callable[[str], None] | None = print,
) -> list[NightReport]:
    """Detail every classified night that is new or out of date (or only ``nights``)."""
    from nightly_bioluminescence import list_night_csvs

    registry = load_reviewed(reviewed_path)
    detail_dir = Path(output_dir) / "pulse_detail"
    reports = []
    for classified_csv in list_night_csvs(Path(output_dir), classified=True):
        night = classified_csv.name[: -len("_hits_classified.csv")]
        if nights is not None and night not in nights:
            continue
        report = detail_night(
            night, classified_csv, detail_dir, nas_root=nas_root, reviewed=registry,
            force=night in redo_nights, progress=progress,
        )
        reports.append(report)
        if progress and report.status != "up_to_date":
            progress(report.describe())
    return reports


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--output-dir", type=Path, default=None, help="NAS output directory (default: mounted share)")
    parser.add_argument("--reviewed", type=Path, default=Path(__file__).with_name("reviewed_hotspots.json"))
    parser.add_argument("--nights", nargs="*", default=None, help="Only these nights")
    parser.add_argument("--redo", action="store_true", help="Re-run the listed nights even if up to date")
    parser.add_argument("--dry-run", action="store_true", help="Report hotspots and track counts without reading video or writing")
    args = parser.parse_args()

    from nightly_bioluminescence import default_nas_output_dir, list_night_csvs, nas_mountpoint

    nas_root = nas_mountpoint()
    output_dir = args.output_dir or default_nas_output_dir()
    nights = set(args.nights) if args.nights else None
    if args.dry_run:
        registry = load_reviewed(args.reviewed)
        for classified_csv in list_night_csvs(output_dir, classified=True):
            night = classified_csv.name[: -len("_hits_classified.csv")]
            if nights is not None and night not in nights:
                continue
            report = detail_night(
                night, classified_csv, output_dir / "pulse_detail",
                nas_root=nas_root, reviewed=registry, write=False,
            )
            print(report.describe())
            for name, entry in report.suggestions.items():
                print(f"  suggested artifacts.json entry for {name}:\n" + json.dumps({name: entry}, indent=2))
        return
    run_pulse_detail(
        output_dir, args.reviewed, nas_root, nights=nights,
        redo_nights=nights if (args.redo and nights) else frozenset(),
    )


if __name__ == "__main__":
    main()
