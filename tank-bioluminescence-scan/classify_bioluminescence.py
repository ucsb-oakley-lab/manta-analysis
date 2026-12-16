#!/usr/bin/env python3
"""Classify scan detections as likely sand reflection or bioluminescence.

The classifier preserves every input row and adds classification features.  It
uses the first frame of the earliest timestamped video for each night to build
a sand reference, then combines that spatial reference with brightness,
morphology, and short-term spatial persistence.
"""

from __future__ import annotations

import argparse
import os
import re
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from moon_state import add_moon_state_metadata


TIMESTAMP_RE = re.compile(r"20\d{6}T\d{6}Z")
ARTIFACT_ROI_NORMALIZED = (0.05, 0.50, 0.08, 0.65)
CANDIDATE_CLASSES = ("bottom_bioluminescence", "uncertain")
CAMERA_WIDTH = 1920
CAMERA_HEIGHT = 1080
SAND_REGION_FIELDS = [
    "night",
    "label",
    "area_pixels",
    "bbox_x",
    "bbox_y",
    "bbox_width",
    "bbox_height",
    "centroid_x",
    "centroid_y",
]


def timestamp_key(value: str) -> tuple[int, str]:
    """Sort timestamped files before legacy files."""
    match = TIMESTAMP_RE.search(Path(str(value)).name)
    return (0, match.group(0)) if match else (1, Path(str(value)).name)


def read_first_frame(video_path: Path) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(video_path))
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def segment_sand(frame: np.ndarray) -> np.ndarray:
    """Return a binary mask for the bright, connected sand region.

    The camera view has sand along the lower edge. Otsu thresholding is
    restricted to the lower half, then only components connected to the lower
    edge are retained. This avoids treating bright timestamp text or equipment
    as sand.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    height, width = gray.shape
    lower = gray[int(height * 0.50) :]
    threshold, _ = cv2.threshold(lower, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    threshold = max(float(threshold), float(np.percentile(lower, 55)))
    candidate = np.zeros_like(gray, dtype=np.uint8)
    candidate[int(height * 0.50) :] = (lower >= threshold).astype(np.uint8) * 255
    kernel = np.ones((9, 9), dtype=np.uint8)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, kernel)
    candidate = cv2.morphologyEx(candidate, cv2.MORPH_OPEN, np.ones((5, 5), dtype=np.uint8))

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    mask = np.zeros_like(candidate)
    bottom_row = height - 1
    components = [
        label
        for label in range(1, count)
        if stats[label, cv2.CC_STAT_AREA] >= 500
        and labels[bottom_row, :].tolist().count(label) > 0
    ]
    if components:
        mask[np.isin(labels, components)] = 255
    return mask


def save_sand_regions(mask: np.ndarray, night: str, output_dir: Path) -> list[dict[str, object]]:
    count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
    regions: list[dict[str, object]] = []
    for label in range(1, count):
        x, y, width, height, area = stats[label]
        if area < 500:
            continue
        regions.append(
            {
                "night": night,
                "label": label,
                "area_pixels": int(area),
                "bbox_x": int(x),
                "bbox_y": int(y),
                "bbox_width": int(width),
                "bbox_height": int(height),
                "centroid_x": float(centroids[label][0]),
                "centroid_y": float(centroids[label][1]),
            }
        )
    cv2.imwrite(str(output_dir / f"sand_mask_{night}.png"), mask)
    return regions


def write_sand_regions(regions: list[dict[str, object]], output_path: Path) -> None:
    pd.DataFrame(regions, columns=SAND_REGION_FIELDS).to_csv(output_path, index=False)


def build_reference(
    df: pd.DataFrame, output_dir: Path
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], list[dict[str, object]]]:
    masks: dict[str, np.ndarray] = {}
    reference_grays: dict[str, np.ndarray] = {}
    regions: list[dict[str, object]] = []
    timestamped = df[df["video"].map(lambda value: bool(TIMESTAMP_RE.search(Path(str(value)).name)))].copy()
    for night, night_df in timestamped.groupby(timestamped["night"].astype(str)):
        video = sorted(night_df["video"].dropna().unique(), key=timestamp_key)[0]
        frame = read_first_frame(Path(video))
        if frame is None:
            print(f"Warning: could not read reference frame for {night}: {video}")
            continue
        mask = segment_sand(frame)
        masks[night] = mask
        reference_grays[night] = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        regions.extend(save_sand_regions(mask, night, output_dir))
    return masks, reference_grays, regions


def add_track_features(df: pd.DataFrame, track_size: int) -> pd.DataFrame:
    result = df.copy()
    result["bbox_area"] = result["bbox_width"] * result["bbox_height"]
    result["compactness"] = result["area"] / result["bbox_area"].replace(0, np.nan)
    result["spatial_track_x"] = np.rint(result["x"] / track_size).astype("Int64")
    result["spatial_track_y"] = np.rint(result["y"] / track_size).astype("Int64")
    group_columns = ["video", "spatial_track_x", "spatial_track_y"]
    grouped = result.groupby(group_columns, dropna=False)
    result["track_count"] = grouped["frame"].transform("size")
    result["track_first_sec"] = grouped["time_sec"].transform("min")
    result["track_last_sec"] = grouped["time_sec"].transform("max")
    result["track_span_sec"] = result["track_last_sec"] - result["track_first_sec"]
    return result


EVENT_MAX_GAP_SEC = 1.0
EVENT_MAX_BOX_GAP_PX = 16
EVENT_COLUMNS = ["event_id", "event_rows", "event_first_sec", "event_last_sec"]


def assign_events(
    df: pd.DataFrame,
    rows: pd.Series | None = None,
    max_gap_sec: float = EVENT_MAX_GAP_SEC,
    max_box_gap_px: float = EVENT_MAX_BOX_GAP_PX,
) -> pd.DataFrame:
    """Merge detections of one flash into events.

    The scan samples a few frames per second, so one flash is often caught in
    two or more samples, and a growing or drifting blob can move its centroid
    into another ``spatial_track`` cell.  Detections in the same video are
    linked when they are at most ``max_gap_sec`` apart and their boxes are at
    most ``max_box_gap_px`` apart; events are the connected groups.  Only
    ``rows`` (a boolean mask, default all) take part; other rows get no event.

    Adds ``event_id`` (``<video stem>_f<first frame>``), ``event_rows``,
    ``event_first_sec`` and ``event_last_sec``.
    """
    result = df.drop(columns=[column for column in EVENT_COLUMNS if column in df.columns])
    for column in EVENT_COLUMNS:
        result[column] = pd.Series(np.nan, index=result.index, dtype=object if column == "event_id" else float)
    if rows is None:
        rows = pd.Series(True, index=result.index)
    subset = result.loc[rows.to_numpy(bool)]
    if subset.empty:
        return result

    positions = {index: number for number, index in enumerate(subset.index)}
    parent = list(range(len(subset)))

    def find(item: int) -> int:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    for _, group in subset.groupby("video", sort=False):
        group = group.sort_values("time_sec")
        times = group["time_sec"].to_numpy(float)
        x0 = group["bbox_x"].to_numpy(float)
        y0 = group["bbox_y"].to_numpy(float)
        x1 = x0 + group["bbox_width"].to_numpy(float)
        y1 = y0 + group["bbox_height"].to_numpy(float)
        ids = [positions[index] for index in group.index]
        start = 0
        for i in range(len(group)):
            while times[i] - times[start] > max_gap_sec:
                start += 1
            for j in range(start, i):
                gap_x = max(0.0, max(x0[i], x0[j]) - min(x1[i], x1[j]))
                gap_y = max(0.0, max(y0[i], y0[j]) - min(y1[i], y1[j]))
                if max(gap_x, gap_y) <= max_box_gap_px:
                    root_i, root_j = find(ids[i]), find(ids[j])
                    if root_i != root_j:
                        parent[root_i] = root_j

    roots = pd.Series([find(positions[index]) for index in subset.index], index=subset.index)
    grouped = subset.groupby(roots)
    first_frame = grouped["frame"].transform("min").astype(int)
    stems = subset["video"].map(lambda value: Path(str(value)).stem)
    result.loc[subset.index, "event_id"] = stems + "_f" + first_frame.astype(str)
    result.loc[subset.index, "event_rows"] = grouped["frame"].transform("size").astype(float)
    result.loc[subset.index, "event_first_sec"] = grouped["time_sec"].transform("min")
    result.loc[subset.index, "event_last_sec"] = grouped["time_sec"].transform("max")
    return result


def classify(
    df: pd.DataFrame,
    masks: dict[str, np.ndarray],
    reference_grays: dict[str, np.ndarray],
    min_track_span: float,
) -> pd.DataFrame:
    result = add_track_features(df, track_size=12)
    result["in_sand_reference"] = False
    result["reference_brightness"] = np.nan

    for index, row in result.iterrows():
        night = str(row["night"])
        mask = masks.get(night)
        gray = reference_grays.get(night)
        if mask is None or gray is None:
            continue
        x = int(round(float(row["x"])))
        y = int(round(float(row["y"])))
        if not (0 <= x < mask.shape[1] and 0 <= y < mask.shape[0]):
            continue
        radius = 5
        y0, y1 = max(0, y - radius), min(mask.shape[0], y + radius + 1)
        x0, x1 = max(0, x - radius), min(mask.shape[1], x + radius + 1)
        patch = mask[y0:y1, x0:x1]
        result.at[index, "in_sand_reference"] = bool(np.mean(patch > 0) >= 0.35)
        result.at[index, "reference_brightness"] = float(np.mean(gray[y0:y1, x0:x1]))

    result["brightness_lift"] = result["mean_intensity"] - result["reference_brightness"]
    track_columns = ["video", "spatial_track_x", "spatial_track_y"]
    track_groups = result.groupby(track_columns, dropna=False)
    result["track_bright_fraction"] = track_groups["mean_intensity"].transform(
        lambda values: float(((values >= 210) & (result.loc[values.index, "max_intensity"] >= 250)).mean())
    )
    result["track_peak_mean_intensity"] = track_groups["mean_intensity"].transform("max")
    result["reflection_score"] = 0
    result.loc[result["in_sand_reference"], "reflection_score"] += 1
    result.loc[result["track_span_sec"] >= min_track_span, "reflection_score"] += 1
    result.loc[result["mean_intensity"] < 190, "reflection_score"] += 1
    result.loc[result["max_intensity"] < 245, "reflection_score"] += 1
    result.loc[result["compactness"] < 0.35, "reflection_score"] += 1

    result["classification"] = "uncertain"
    reflection = result["reflection_score"] >= 3
    bright_bottom = (
        (result["mean_intensity"] >= 210) & (result["max_intensity"] >= 250)
    ) | (result["track_bright_fraction"] >= 0.25)
    result.loc[reflection & ~bright_bottom, "classification"] = "reflection_suspect"
    result.loc[bright_bottom & (result["reflection_score"] <= 2), "classification"] = "bottom_bioluminescence"
    result["classification_reason"] = np.select(
        [result["classification"].eq("reflection_suspect"), result["classification"].eq("bottom_bioluminescence")],
        ["sand reference + persistence/brightness/morphology", "bright, saturated, compact pulse despite spatial persistence"],
        default="mixed or insufficient evidence",
    )
    x0, y0, x1, y1 = (
        int(CAMERA_WIDTH * ARTIFACT_ROI_NORMALIZED[0]),
        int(CAMERA_HEIGHT * ARTIFACT_ROI_NORMALIZED[1]),
        int(CAMERA_WIDTH * ARTIFACT_ROI_NORMALIZED[2]),
        int(CAMERA_HEIGHT * ARTIFACT_ROI_NORMALIZED[3]),
    )
    artifact = (
        result["x"].ge(x0)
        & result["x"].lt(x1)
        & result["y"].ge(y0)
        & result["y"].lt(y1)
    )
    result.loc[artifact, "classification"] = "excluded_artifact"
    result.loc[artifact, "classification_reason"] = "fixed out-of-tank artifact ROI"
    # Events group candidate rows only; pulse_detail regroups after artifact masks.
    return assign_events(result, result["classification"].isin(CANDIDATE_CLASSES))


def write_classified_csv(df: pd.DataFrame, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=output_path.parent,
            prefix=f".{output_path.name}.", suffix=".tmp", delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        df.to_csv(temp_path, index=False)
        os.replace(temp_path, output_path)
        temp_path = None
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Raw bioluminescence detections CSV")
    parser.add_argument("--output", type=Path, required=True, help="Classified detections CSV")
    parser.add_argument("--reference-output", type=Path, default=None, help="Directory for sand masks and region CSV")
    parser.add_argument("--simulator-log", type=Path, default=None, help="CSV log anchoring simulator time to actual wall-clock time")
    parser.add_argument("--min-track-span", type=float, default=30.0, help="Seconds for a persistent spatial track")
    args = parser.parse_args()

    df = pd.read_csv(args.input)
    required = {"night", "video", "frame", "time_sec", "x", "y", "area", "mean_intensity", "max_intensity", "bbox_width", "bbox_height"}
    missing = required.difference(df.columns)
    if missing:
        raise SystemExit(f"Input CSV is missing columns: {', '.join(sorted(missing))}")
    reference_output = args.reference_output or args.output.parent / "sand_references"
    if df.empty:
        # A night with no detections still gets a classified file, so it is not retried every run.
        reference_output.mkdir(parents=True, exist_ok=True)
        empty = df.reindex(columns=[*df.columns, "classification", "classification_reason"])
        write_sand_regions([], reference_output / "sand_regions.csv")
        write_classified_csv(empty, args.output)
        print(f"No detections in {args.input}; wrote an empty classified CSV to {args.output}")
        return
    if args.simulator_log is not None:
        if not args.simulator_log.exists():
            raise SystemExit(f"Simulator log does not exist: {args.simulator_log}")
        df = add_moon_state_metadata(df, args.simulator_log)
    reference_output.mkdir(parents=True, exist_ok=True)
    masks, reference_grays, regions = build_reference(df, reference_output)
    result = classify(df, masks, reference_grays, args.min_track_span)
    write_sand_regions(regions, reference_output / "sand_regions.csv")
    write_classified_csv(result, args.output)
    print(f"Wrote {len(result)} classified detections to {args.output}")
    print(f"Wrote {len(regions)} sand reference regions to {reference_output / 'sand_regions.csv'}")
    print(result["classification"].value_counts(dropna=False).to_string())


if __name__ == "__main__":
    main()
