#!/usr/bin/env python3
"""Overlay detector-reported blob locations on a review clip."""

from __future__ import annotations

import argparse
import csv
import subprocess
from collections import defaultdict
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("clip", type=Path)
    parser.add_argument("detections", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-offset", type=float, required=True)
    parser.add_argument("--source-video-suffix", required=True)
    return parser.parse_args()


def load_detections(path: Path, video_suffix: str, start: float, duration: float):
    by_time: dict[float, list[dict[str, float]]] = defaultdict(list)
    with path.open(newline="") as handle:
        for row in csv.DictReader(handle):
            if not row["video"].endswith(video_suffix):
                continue
            time_sec = float(row["time_sec"])
            if start <= time_sec < start + duration:
                by_time[time_sec].append(
                    {
                        key: float(row[key])
                        for key in (
                            "x",
                            "y",
                            "bbox_x",
                            "bbox_y",
                            "bbox_width",
                            "bbox_height",
                        )
                    }
                )
    return sorted(by_time.items())


def main() -> None:
    args = parse_args()
    capture = cv2.VideoCapture(str(args.clip))
    fps = capture.get(cv2.CAP_PROP_FPS)
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = frames / fps
    detections = load_detections(
        args.detections, args.source_video_suffix, args.source_offset, duration
    )
    if not detections:
        raise SystemExit("No detections overlap the requested clip")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    encoder = subprocess.Popen(
        [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "18",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(args.output),
        ],
        stdin=subprocess.PIPE,
    )

    sample_index = 0
    frame_index = 0
    yellow = (0, 255, 255)
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        source_time = args.source_offset + frame_index / fps
        while (
            sample_index + 1 < len(detections)
            and abs(detections[sample_index + 1][0] - source_time)
            <= abs(detections[sample_index][0] - source_time)
        ):
            sample_index += 1
        sample_time, blobs = detections[sample_index]
        if abs(sample_time - source_time) <= 0.45:
            for blob in blobs:
                x = round(blob["x"])
                y = round(blob["y"])
                bx = round(blob["bbox_x"])
                by = round(blob["bbox_y"])
                bw = round(blob["bbox_width"])
                bh = round(blob["bbox_height"])
                pad = 12
                cv2.rectangle(
                    frame,
                    (max(0, bx - pad), max(0, by - pad)),
                    (min(width - 1, bx + bw + pad), min(height - 1, by + bh + pad)),
                    yellow,
                    4,
                )
                cv2.circle(frame, (x, y), 10, yellow, 3)
                cv2.line(frame, (x - 16, y), (x + 16, y), yellow, 2)
                cv2.line(frame, (x, y - 16), (x, y + 16), yellow, 2)
            label = f"DETECTOR BLOBS: {len(blobs)}"
        else:
            label = "DETECTOR BLOBS: 0"
        cv2.rectangle(frame, (18, 18), (430, 72), (0, 0, 0), -1)
        cv2.putText(
            frame,
            label,
            (30, 57),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            yellow,
            2,
            cv2.LINE_AA,
        )
        assert encoder.stdin is not None
        encoder.stdin.write(frame.tobytes())
        frame_index += 1

    capture.release()
    assert encoder.stdin is not None
    encoder.stdin.close()
    if encoder.wait() != 0:
        raise SystemExit("ffmpeg encoding failed")
    print(f"Annotated {frame_index} frames using {sum(len(b) for _, b in detections)} detections")
    print(args.output)


if __name__ == "__main__":
    main()
