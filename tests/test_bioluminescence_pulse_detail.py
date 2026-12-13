import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "tank-bioluminescence-scan"
    / "pulse_detail.py"
)
sys.path.insert(0, str(MODULE_PATH.parent))
spec = importlib.util.spec_from_file_location("bioluminescence_pulse_detail", MODULE_PATH)
pulse_detail = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = pulse_detail  # dataclasses look their module up here
spec.loader.exec_module(pulse_detail)


def make_trace(values, fps=30.0, peak_index=None):
    values = np.asarray(values, dtype=float)
    if peak_index is None:
        peak_index = int(np.argmax(values)) if len(values) else 0
    frames = np.arange(len(values))
    return pd.DataFrame(
        {
            "track_id": "t",
            "frame": frames,
            "t_rel": (frames - peak_index) / fps,
            "box_max": values,
            "box_mean": values / 4,
            "bright_px": (values >= 150).astype(int),
            "ring_median": 25.0,
        }
    )


def candidate_row(video, frame, x, y, *, fps=30.0, mean=230.0, classification="bottom_bioluminescence"):
    return {
        "night": "20261211",
        "video": video,
        "frame": frame,
        "time_sec": frame / fps,
        "x": x,
        "y": y,
        "area": 40.0,
        "mean_intensity": mean,
        "max_intensity": 255.0,
        "bbox_x": x - 3,
        "bbox_y": y - 3,
        "bbox_width": 7,
        "bbox_height": 7,
        "spatial_track_x": int(round(x / 12)),
        "spatial_track_y": int(round(y / 12)),
        "classification": classification,
    }


class SummarizeTraceTests(unittest.TestCase):
    def test_square_flash_on_dim_background(self):
        rng = np.random.default_rng(0)
        values = 90 + rng.normal(0, 10, 301)
        values[150:180] = 255
        summary = pulse_detail.summarize_trace(make_trace(values, peak_index=150), 30.0, False)

        self.assertEqual(summary["count"], 1)
        self.assertAlmostEqual(summary["saturated_sec"], 1.0, places=2)
        self.assertAlmostEqual(summary["fwhm_sec"], 1.0, delta=0.1)
        self.assertLess(summary["rise_sec"], 0.1)
        self.assertFalse(summary["truncated"])
        self.assertGreater(summary["lift"], 140)

    def test_glow_lit_across_the_whole_window_has_no_pulse(self):
        summary = pulse_detail.summarize_trace(make_trace(np.full(301, 255.0), peak_index=150), 30.0, False)

        self.assertEqual(summary["count"], 0)
        self.assertFalse(summary["truncated"])

    def test_short_spike_on_a_bright_spot_is_not_truncated(self):
        rng = np.random.default_rng(1)
        values = 195 + rng.normal(0, 3, 301)  # spot already bright for the whole window
        values[150:154] = 255
        summary = pulse_detail.summarize_trace(make_trace(values, peak_index=150), 30.0, False)

        self.assertEqual(summary["count"], 1)
        self.assertLess(summary["fwhm_sec"], 0.3)
        self.assertFalse(summary["truncated"])

    def test_other_pulse_at_the_edge_does_not_truncate_the_measured_pulse(self):
        values = np.full(301, 90.0)
        values[150:180] = 255  # measured pulse, 1 s
        values[280:] = 230  # a dimmer, second pulse still lit at the end of the window
        summary = pulse_detail.summarize_trace(make_trace(values, peak_index=150), 30.0, False)

        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["fwhm_sec"], 1.0, delta=0.1)
        self.assertFalse(summary["truncated"])

    def test_window_cut_by_the_video_start_truncates_a_pulse_at_that_edge(self):
        values = np.full(200, 90.0)
        values[:40] = 255  # pulse already lit in the first frame of the video
        summary = pulse_detail.summarize_trace(make_trace(values, peak_index=10), 30.0, True)

        self.assertTrue(summary["truncated"])

    def test_background_comes_from_the_darker_side(self):
        values = np.full(301, 90.0)
        values[:160] = 255  # glow already on before the window, ends after the peak
        summary = pulse_detail.summarize_trace(make_trace(values, peak_index=150), 30.0, False)

        self.assertEqual(summary["baseline_post"], 90.0)
        self.assertGreater(summary["lift"], 150)
        self.assertTrue(summary["truncated"])

    def test_empty_trace_is_a_read_error(self):
        trace = make_trace([])
        self.assertEqual(pulse_detail.summarize_trace(trace, 30.0, False)["status"], "read_error")


class HotspotTests(unittest.TestCase):
    def test_long_lit_spot_is_flagged_but_scattered_flashes_are_not(self):
        rows = [candidate_row("a.mp4", 12 * i, 100, 200, mean=200) for i in range(400)]  # 400 samples = 160 s
        rows += [candidate_row("a.mp4", 12 * i, 300 + 40 * i, 600) for i in range(20)]
        candidates = pd.DataFrame(rows)

        hotspots, membership = pulse_detail.find_hotspots(candidates, "20261211", interval_sec=0.4)

        self.assertEqual(len(hotspots), 1)
        spot = hotspots.iloc[0]
        self.assertTrue(spot["x0"] <= 100 <= spot["x1"] and spot["y0"] <= 200 <= spot["y1"])
        self.assertEqual(spot["reviewed_as"], "")
        self.assertTrue(membership.iloc[:400].ne("").all())
        self.assertTrue(membership.iloc[400:].eq("").all())

    def test_reviewed_spot_is_reported_as_reviewed(self):
        candidates = pd.DataFrame([candidate_row("a.mp4", 12 * i, 100, 200) for i in range(400)])
        reviewed = {"bottom_glow": {"nights": ["20261211"], "roi": [50, 150, 150, 250]}}

        hotspots, _ = pulse_detail.find_hotspots(
            candidates, "20261211", pulse_detail.reviewed_for_night(reviewed, "20261211"), interval_sec=0.4
        )

        self.assertEqual(hotspots.iloc[0]["reviewed_as"], "bottom_glow")

    def test_suggested_artifact_entry_uses_relative_reference_video(self):
        spot = pd.Series(
            {"night": "20261211", "lit_sec": 160.0, "peak_video": "/nas/aquarium/2026Pan/20261211/clip.mp4",
             "peak_time_sec": 12.5, "x0": 1, "y0": 2, "x1": 30, "y1": 40, "peak_x": 10, "peak_y": 20}
        )
        entry = pulse_detail.suggested_artifact_entry(spot)

        self.assertEqual(entry["reference_video"], "20261211/clip.mp4")
        self.assertEqual(entry["roi"], [1, 2, 30, 40])
        self.assertEqual(entry["nights"], ["20261211"])


class VideoPathTests(unittest.TestCase):
    def test_mac_paths_are_mapped_onto_the_mounted_share(self):
        with tempfile.TemporaryDirectory() as directory:
            nas = Path(directory)
            video = nas / "aquarium" / "2026Pan" / "20261115" / "clip.mp4"
            video.parent.mkdir(parents=True)
            video.write_bytes(b"")

            resolved = pulse_detail.resolve_video_path(
                "/Volumes/oakley_lab/aquarium/2026Pan/20261115/clip.mp4", nas
            )

            self.assertEqual(resolved, video)
            self.assertIsNone(pulse_detail.resolve_video_path("/Volumes/oakley_lab/missing.mp4", nas))


class DetailNightTests(unittest.TestCase):
    def write_video(self, path, frames=180, fps=30.0, flash=(80, 110), spot=(40, 30)):
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (96, 64))
        self.assertTrue(writer.isOpened())
        for index in range(frames):
            frame = np.full((64, 96, 3), 20, dtype=np.uint8)
            if flash[0] <= index < flash[1]:
                cv2.circle(frame, spot, 3, (255, 255, 255), -1)
            writer.write(frame)
        writer.release()

    def test_night_is_measured_joined_cached_and_recomputed(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            self.write_video(video)
            rows = [candidate_row(str(video), 90, 40, 30), candidate_row(str(video), 96, 40, 30)]
            rows.append({**candidate_row(str(video), 30, 70, 50), "classification": "reflection_suspect"})
            classified = root / "20261211_hits_classified.csv"
            pd.DataFrame(rows).to_csv(classified, index=False)
            original = pd.read_csv(classified)
            detail_dir = root / "pulse_detail"

            report = pulse_detail.detail_night("20261211", classified, detail_dir, nas_root=None)

            self.assertEqual((report.tracks, report.measured, report.cached), (1, 1, 0))
            result = pd.read_csv(classified)
            pd.testing.assert_frame_equal(original, result[original.columns])
            self.assertEqual(result.loc[0, "pulse_status"], "measured")
            self.assertEqual(result.loc[0, "pulse_count"], 1)
            self.assertAlmostEqual(result.loc[0, "pulse_saturated_sec"], 1.0, delta=0.1)
            self.assertTrue(pd.isna(result.loc[2, "pulse_status"]))
            traces = pd.read_csv(detail_dir / "20261211_pulse_traces.csv.gz")
            self.assertEqual(len(traces), 180)  # +-5 s around frame 90 is clipped to the whole 180-frame video

            again = pulse_detail.detail_night("20261211", classified, detail_dir, nas_root=None)
            self.assertEqual(again.status, "up_to_date")

            forced = pulse_detail.detail_night("20261211", classified, detail_dir, nas_root=None, force=True)
            self.assertEqual((forced.measured, forced.cached), (0, 1))
            self.assertEqual(pd.read_csv(classified).loc[0, "pulse_count"], 1)

    def test_tracks_in_unreviewed_hotspot_are_skipped(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            video = root / "clip.mp4"
            self.write_video(video)
            rows = [candidate_row(str(video), 12 * i, 40, 30) for i in range(400)]  # 0.4 s apart: 160 s lit
            classified = root / "20261211_hits_classified.csv"
            pd.DataFrame(rows).to_csv(classified, index=False)

            report = pulse_detail.detail_night("20261211", classified, root / "pulse_detail", nas_root=None)

            self.assertEqual(report.skipped_hotspot, 1)
            self.assertEqual(report.measured, 0)
            self.assertIn("POSSIBLE NEW ARTIFACT", report.describe())
            self.assertEqual(pd.read_csv(classified).loc[0, "pulse_status"], "skipped_hotspot")

            reviewed = {"probe_glow": {"nights": ["20261211"], "roi": [0, 0, 96, 64]}}
            report = pulse_detail.detail_night(
                "20261211", classified, root / "pulse_detail", nas_root=None, reviewed=reviewed
            )
            self.assertEqual((report.skipped_hotspot, report.measured), (0, 1))
            self.assertIn("reviewed as 'probe_glow'", report.describe())


if __name__ == "__main__":
    unittest.main()
