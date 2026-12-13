"""Trace the sand surface for each night and place pulses above or in the sand.

The camera looks down on the sand, so in the image the sand surface is a bright
band at the bottom of the tank, rising to the right where the sand is mounded
and more of its surface is in view. On the left the surface is mostly below the
camera's view. A pulse below the traced line is on the sand surface; a pulse
well above it is in the water. The sand is rearranged from night to night, so
the line is traced again for every night from a lit frame near the start of
that night's video.

Outputs, in ``output/sand_line/``:

- ``<night>_sand_line.csv``: the line as ``x, y`` points every 10 px.
- ``<night>_sand_line.jpg``: the frame it was traced from, with the line drawn,
  to check by eye.

A traced line is kept until its files are deleted or the night is redone
(``--redo`` or ``redo_nights``).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# Tank interior in the camera image (the camera has not moved between nights).
TANK_X0 = 200
TANK_X1 = 1380
SEARCH_Y0 = 760  # the sand surface is never above this row
FRAME_HEIGHT = 1080
LINE_STEP_PX = 10
# A column's sand starts at the highest row from which this share of the pixels
# down to the bottom of the frame is bright.
SAND_FILL_FRACTION = 0.85
# Rolling median across columns, wide enough to remove objects standing on the
# sand (the white fitting is about 90 px wide).
SMOOTH_WINDOW_PX = 201
# Pulses up to this far above the line are counted as near the sand surface.
NEAR_SURFACE_PX = 40
ZONES = ("sand", "near_surface", "water")
SAMPLE_TIMES_SEC = (30, 300, 900)
SAMPLE_VIDEOS = 3
VIDEO_SUFFIXES = {".mp4", ".avi", ".mov", ".mkv", ".m4v", ".ts"}


def trace_sand_line(frame: np.ndarray) -> pd.DataFrame:
    """Sand surface in one lit frame, as ``x, y`` points every ``LINE_STEP_PX`` px."""
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (9, 9), 0)
    height = gray.shape[0]
    region = gray[SEARCH_Y0:height, TANK_X0 : TANK_X1 + 1]
    threshold, _ = cv2.threshold(region, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = region >= threshold
    rows = bright.shape[0]
    # Share of bright pixels from each row down to the bottom of the frame.
    below = np.cumsum(bright[::-1], axis=0)[::-1] / np.arange(rows, 0, -1)[:, None]
    qualifies = (below >= SAND_FILL_FRACTION) & bright
    tops = np.where(qualifies.any(axis=0), qualifies.argmax(axis=0), rows - 1) + SEARCH_Y0
    smooth = pd.Series(tops.astype(float)).rolling(SMOOTH_WINDOW_PX, center=True, min_periods=1).median()
    xs = np.arange(TANK_X0, TANK_X1 + 1, LINE_STEP_PX)
    return pd.DataFrame({"x": xs, "y": np.round(smooth.to_numpy()[xs - TANK_X0], 1)})


def line_y_at(line: pd.DataFrame, x: np.ndarray | pd.Series | float) -> np.ndarray:
    """Sand-line row at each x; outside the tank the nearest end is used."""
    return np.interp(np.asarray(x, dtype=float), line["x"].to_numpy(float), line["y"].to_numpy(float))


def zone_for_height(height_px: np.ndarray | pd.Series) -> np.ndarray:
    """Zone from the height above the sand line (image rows; positive is above)."""
    height = np.asarray(height_px, dtype=float)
    zones = np.select([height <= 0, height <= NEAR_SURFACE_PX], [ZONES[0], ZONES[1]], default=ZONES[2])
    return np.where(np.isfinite(height), zones, "")


def lit_frame(night_dir: Path) -> np.ndarray | None:
    """Brightest of a few frames from the night's first videos (the dusk lighting)."""
    videos = sorted(path for path in night_dir.iterdir() if path.suffix.lower() in VIDEO_SUFFIXES)
    best: tuple[float, np.ndarray] | None = None
    for video in videos[:SAMPLE_VIDEOS]:
        capture = cv2.VideoCapture(str(video))
        try:
            for seconds in SAMPLE_TIMES_SEC:
                capture.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000)
                ok, frame = capture.read()
                if ok and (best is None or frame.mean() > best[0]):
                    best = (float(frame.mean()), frame)
        finally:
            capture.release()
    return None if best is None else best[1]


def draw_line(frame: np.ndarray, line: pd.DataFrame, label: str) -> np.ndarray:
    gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    image = cv2.cvtColor(cv2.equalizeHist(gray), cv2.COLOR_GRAY2BGR)
    points = np.column_stack([line["x"], line["y"]]).astype(np.int32)
    cv2.polylines(image, [points], False, (0, 255, 0), 3)
    near = points.copy()
    near[:, 1] -= NEAR_SURFACE_PX
    cv2.polylines(image, [near], False, (0, 200, 255), 1)
    cv2.putText(image, label, (20, FRAME_HEIGHT - 20), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    return cv2.resize(image, (960, 540))


def sand_line_paths(line_dir: Path, night: str) -> tuple[Path, Path]:
    return line_dir / f"{night}_sand_line.csv", line_dir / f"{night}_sand_line.jpg"


def ensure_sand_lines(
    output_dir: Path,
    video_root: Path,
    nights: list[str] | set[str],
    *,
    redo_nights: set[str] | frozenset[str] = frozenset(),
    progress=print,
) -> dict[str, pd.DataFrame]:
    """Trace the sand line for nights without one; return every available line."""
    line_dir = Path(output_dir) / "sand_line"
    line_dir.mkdir(parents=True, exist_ok=True)
    lines: dict[str, pd.DataFrame] = {}
    for night in sorted({str(value) for value in nights}):
        csv_path, image_path = sand_line_paths(line_dir, night)
        if csv_path.is_file() and night not in redo_nights:
            lines[night] = pd.read_csv(csv_path)
            continue
        night_dir = Path(video_root) / night
        frame = lit_frame(night_dir) if night_dir.is_dir() else None
        if frame is None:
            if progress:
                progress(f"{night}: no video frame to trace the sand line from")
            continue
        line = trace_sand_line(frame)
        line.to_csv(csv_path, index=False)
        cv2.imwrite(str(image_path), draw_line(frame, line, f"{night} sand line"))
        lines[night] = line
        if progress:
            progress(f"{night}: traced sand line ({image_path})")
    return lines


def add_sand_zone(pulses: pd.DataFrame, lines: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Add ``x``, ``y``, ``height_above_sand_px`` and ``sand_zone`` to pulse summaries.

    ``pulses`` needs ``night`` and the ``box_*`` columns of the pulse summaries.
    Nights without a sand line get an empty zone.
    """
    result = pulses.copy()
    result["x"] = (result["box_x0"] + result["box_x1"]) / 2
    result["y"] = (result["box_y0"] + result["box_y1"]) / 2
    nights = result["night"].astype(str).to_numpy()
    x = result["x"].to_numpy(float)
    height = np.full(len(result), np.nan)
    for night, line in lines.items():
        rows = nights == str(night)  # positional, so a repeated index cannot misplace values
        height[rows] = line_y_at(line, x[rows]) - result["y"].to_numpy(float)[rows]
    result["height_above_sand_px"] = height
    result["sand_zone"] = zone_for_height(height)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--nights", nargs="*", default=None, help="Only these nights (default: every scanned night)")
    parser.add_argument("--redo", action="store_true", help="Trace the listed nights again")
    args = parser.parse_args()

    from nightly_bioluminescence import default_nas_output_dir, list_night_csvs, nas_mountpoint

    output_dir = default_nas_output_dir()
    video_root = nas_mountpoint() / "aquarium" / "2026Pan"
    nights = args.nights or [path.name[:8] for path in list_night_csvs(output_dir, classified=True)]
    ensure_sand_lines(output_dir, video_root, nights, redo_nights=set(nights) if args.redo else frozenset())


if __name__ == "__main__":
    main()
