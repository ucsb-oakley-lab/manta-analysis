#!/usr/bin/env python3
"""Build fixed-camera artifact masks and apply them to detection CSVs.

Artifact definitions live in ``artifacts.json``.  Mask generation and CSV
relabeling are deliberately separate commands so a generated mask can be
inspected before it affects any detections.
"""

from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd


def load_registry(path: Path) -> dict[str, dict[str, Any]]:
    with path.open(encoding="utf-8") as stream:
        registry = json.load(stream)
    if not isinstance(registry, dict):
        raise ValueError("Artifact registry must be a JSON object")
    return registry


def artifact_applies(definition: dict[str, Any], night: str, video: str) -> bool:
    nights = {str(value) for value in definition.get("nights", [])}
    if str(night) not in nights:
        return False
    videos = definition.get("videos")
    if not videos:
        return True
    name = Path(str(video)).name
    return name in {Path(str(value)).name for value in videos}


def read_video_frame(video: Path, time_sec: float) -> np.ndarray:
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise FileNotFoundError(f"Could not open reference video: {video}")
    capture.set(cv2.CAP_PROP_POS_MSEC, float(time_sec) * 1000.0)
    ok, frame = capture.read()
    capture.release()
    if not ok:
        raise RuntimeError(f"Could not read {video} at {time_sec:.3f} seconds")
    return frame


def segment_artifact(frame: np.ndarray, definition: dict[str, Any]) -> np.ndarray:
    """Segment bright, connected hardware inside a constrained ROI."""
    height, width = frame.shape[:2]
    x0, y0, x1, y1 = (int(value) for value in definition["roi"])
    if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
        raise ValueError(f"Artifact ROI is outside the {width}x{height} frame")

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    roi_gray = cv2.GaussianBlur(gray[y0:y1, x0:x1], (5, 5), 0)
    threshold = definition.get("threshold")
    if threshold is None:
        threshold = float(np.percentile(roi_gray, definition.get("threshold_percentile", 98.0)))
    candidate = (roi_gray >= float(threshold)).astype(np.uint8) * 255
    candidate = cv2.morphologyEx(
        candidate, cv2.MORPH_CLOSE, np.ones((7, 7), dtype=np.uint8)
    )
    candidate = cv2.morphologyEx(
        candidate, cv2.MORPH_OPEN, np.ones((3, 3), dtype=np.uint8)
    )

    count, labels, stats, _ = cv2.connectedComponentsWithStats(candidate, connectivity=8)
    selected: set[int] = set()
    seed_radius = int(definition.get("seed_radius", 25))
    for seed_x, seed_y in definition.get("seed_points", []):
        local_x, local_y = int(seed_x) - x0, int(seed_y) - y0
        sx0, sx1 = max(0, local_x - seed_radius), min(candidate.shape[1], local_x + seed_radius + 1)
        sy0, sy1 = max(0, local_y - seed_radius), min(candidate.shape[0], local_y + seed_radius + 1)
        selected.update(int(value) for value in np.unique(labels[sy0:sy1, sx0:sx1]) if value)

    if not selected:
        minimum_area = int(definition.get("minimum_component_area", 100))
        selected = {
            label for label in range(1, count) if stats[label, cv2.CC_STAT_AREA] >= minimum_area
        }

    local_mask = np.isin(labels, list(selected)).astype(np.uint8) * 255
    guide_points = definition.get("guide_points", [])
    if guide_points:
        local_points = np.array(
            [[int(x) - x0, int(y) - y0] for x, y in guide_points],
            dtype=np.int32,
        ).reshape((-1, 1, 2))
        cv2.polylines(
            local_mask,
            [local_points],
            isClosed=False,
            color=255,
            thickness=int(definition.get("guide_width", 9)),
            lineType=cv2.LINE_AA,
        )
    dilation = int(definition.get("dilation_pixels", 0))
    if dilation:
        size = 2 * dilation + 1
        local_mask = cv2.dilate(
            local_mask,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size)),
        )
    mask = np.zeros((height, width), dtype=np.uint8)
    mask[y0:y1, x0:x1] = local_mask
    return mask


def make_overlay(frame: np.ndarray, mask: np.ndarray) -> np.ndarray:
    overlay = frame.copy()
    tint = np.zeros_like(frame)
    tint[:, :, 2] = 255
    selected = mask > 0
    overlay[selected] = cv2.addWeighted(frame, 0.35, tint, 0.65, 0)[selected]
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, (0, 255, 255), 2)
    return overlay


def resolve_video(definition: dict[str, Any], video_root: Path | None) -> Path:
    reference = Path(definition["reference_video"]).expanduser()
    if reference.is_absolute():
        return reference
    if video_root is None:
        raise ValueError("--video-root is required for a relative reference_video")
    return video_root / reference


def build_mask(
    name: str,
    definition: dict[str, Any],
    output_dir: Path,
    video_root: Path | None,
) -> tuple[Path, Path, Path]:
    video = resolve_video(definition, video_root)
    frame = read_video_frame(video, float(definition["reference_time_sec"]))
    mask = segment_artifact(frame, definition)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_path = output_dir / f"{name}_reference.jpg"
    mask_path = output_dir / f"{name}_mask.png"
    overlay_path = output_dir / f"{name}_overlay.jpg"
    if not cv2.imwrite(str(reference_path), frame):
        raise RuntimeError(f"Could not write {reference_path}")
    if not cv2.imwrite(str(mask_path), mask):
        raise RuntimeError(f"Could not write {mask_path}")
    if not cv2.imwrite(str(overlay_path), make_overlay(frame, mask)):
        raise RuntimeError(f"Could not write {overlay_path}")
    return reference_path, mask_path, overlay_path


def bbox_overlap_fraction(mask: np.ndarray, row: pd.Series) -> float:
    height, width = mask.shape
    x0 = max(0, int(np.floor(float(row["bbox_x"]))))
    y0 = max(0, int(np.floor(float(row["bbox_y"]))))
    x1 = min(width, x0 + max(1, int(np.ceil(float(row["bbox_width"])))))
    y1 = min(height, y0 + max(1, int(np.ceil(float(row["bbox_height"])))))
    if x0 >= x1 or y0 >= y1:
        return 0.0
    return float(np.mean(mask[y0:y1, x0:x1] > 0))


def apply_artifacts(
    detections: pd.DataFrame,
    registry: dict[str, dict[str, Any]],
    mask_dir: Path,
    minimum_overlap: float,
) -> pd.DataFrame:
    required = {"night", "video", "bbox_x", "bbox_y", "bbox_width", "bbox_height"}
    missing = required.difference(detections.columns)
    if missing:
        raise ValueError(f"Detection CSV is missing columns: {', '.join(sorted(missing))}")
    result = detections.copy()
    result["artifact_name"] = ""
    result["artifact_overlap_fraction"] = 0.0
    for name, definition in registry.items():
        mask_path = mask_dir / f"{name}_mask.png"
        mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Artifact mask does not exist: {mask_path}")
        applicable = result["night"].astype(str).isin(
            {str(value) for value in definition.get("nights", [])}
        )
        videos = definition.get("videos")
        if videos:
            video_names = {Path(str(value)).name for value in videos}
            applicable &= result["video"].astype(str).map(lambda value: Path(value).name).isin(video_names)
        indexes = result.index[applicable]
        if indexes.empty:
            continue
        rows = result.loc[indexes]
        height, width = mask.shape
        x0 = np.floor(rows["bbox_x"].to_numpy(dtype=float)).astype(int).clip(0, width)
        y0 = np.floor(rows["bbox_y"].to_numpy(dtype=float)).astype(int).clip(0, height)
        box_width = np.ceil(rows["bbox_width"].to_numpy(dtype=float)).astype(int).clip(1)
        box_height = np.ceil(rows["bbox_height"].to_numpy(dtype=float)).astype(int).clip(1)
        x1 = (x0 + box_width).clip(0, width)
        y1 = (y0 + box_height).clip(0, height)
        integral = cv2.integral((mask > 0).astype(np.uint8))
        covered = integral[y1, x1] - integral[y0, x1] - integral[y1, x0] + integral[y0, x0]
        area = np.maximum(1, (x1 - x0) * (y1 - y0))
        overlaps = covered / area
        matched = overlaps >= minimum_overlap
        matched_indexes = indexes[matched]
        result.loc[matched_indexes, "artifact_name"] = name
        result.loc[matched_indexes, "artifact_overlap_fraction"] = overlaps[matched]
    excluded = result["artifact_name"].ne("")
    if "classification" in result.columns:
        result.loc[excluded, "classification"] = "excluded_artifact"
    if "classification_reason" in result.columns:
        result.loc[excluded, "classification_reason"] = (
            "fixed artifact mask: " + result.loc[excluded, "artifact_name"]
        )
    return result


def atomic_write_csv(data: pd.DataFrame, output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=output.parent, prefix=f".{output.name}.", suffix=".tmp", delete=False
        ) as stream:
            temporary = Path(stream.name)
        data.to_csv(temporary, index=False)
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def apply_csv(
    input_path: Path,
    output_path: Path,
    registry: dict[str, dict[str, Any]],
    mask_dir: Path,
    minimum_overlap: float,
    chunk_size: int = 100_000,
) -> tuple[int, int]:
    """Stream a large detection CSV into a non-destructive relabeled copy."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary: Path | None = None
    total = 0
    excluded = 0
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", dir=output_path.parent, prefix=f".{output_path.name}.",
            suffix=".tmp", delete=False,
        ) as stream:
            temporary = Path(stream.name)
            first = True
            for chunk in pd.read_csv(input_path, chunksize=chunk_size):
                result = apply_artifacts(chunk, registry, mask_dir, minimum_overlap)
                result.to_csv(stream, index=False, header=first)
                first = False
                total += len(result)
                excluded += int(result["artifact_name"].ne("").sum())
        os.replace(temporary, output_path)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return total, excluded


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, default=Path(__file__).with_name("artifacts.json"))
    subparsers = parser.add_subparsers(dest="command", required=True)

    build = subparsers.add_parser("build-mask", help="Generate reviewable mask assets")
    build.add_argument("artifact")
    build.add_argument("--output-dir", type=Path, required=True)
    build.add_argument("--video-root", type=Path)

    apply = subparsers.add_parser("apply", help="Relabel detections overlapping approved masks")
    apply.add_argument("--input", type=Path, required=True)
    apply.add_argument("--output", type=Path, required=True)
    apply.add_argument("--mask-dir", type=Path, required=True)
    apply.add_argument("--minimum-overlap", type=float, default=0.25)

    args = parser.parse_args()
    registry = load_registry(args.registry)
    if args.command == "build-mask":
        if args.artifact not in registry:
            raise SystemExit(f"Unknown artifact: {args.artifact}")
        paths = build_mask(args.artifact, registry[args.artifact], args.output_dir, args.video_root)
        for path in paths:
            print(path)
    else:
        total, excluded = apply_csv(
            args.input, args.output, registry, args.mask_dir, args.minimum_overlap
        )
        print(f"Relabeled {excluded} of {total} detections")
        print(args.output)


if __name__ == "__main__":
    main()
