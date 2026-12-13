import importlib.util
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
    / "sand_line.py"
)
sys.path.insert(0, str(MODULE_PATH.parent))
spec = importlib.util.spec_from_file_location("bioluminescence_sand_line", MODULE_PATH)
sand_line = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = sand_line
spec.loader.exec_module(sand_line)


def tank_frame(surface_y, *, fitting=None, seed=0):
    """Dark water above a bright sand surface at ``surface_y(x)``; optional bright fitting."""
    rng = np.random.default_rng(seed)
    frame = (25 + rng.normal(0, 4, (1080, 1920))).clip(0, 255)
    columns = np.arange(1920)
    rows = np.arange(1080)[:, None]
    frame[rows >= surface_y(columns)[None, :]] = 80
    if fitting is not None:
        x0, x1, top = fitting
        frame[top:, x0:x1] = 90
    return frame.astype(np.uint8)


def sloped(x):
    return np.interp(x, [0, 700, 1300, 1919], [1050, 1050, 900, 900])


class TraceSandLineTests(unittest.TestCase):
    def test_follows_a_sloped_sand_surface(self):
        line = sand_line.trace_sand_line(tank_frame(sloped))

        error = np.abs(sand_line.line_y_at(line, line["x"]) - sloped(line["x"].to_numpy()))
        self.assertLess(np.median(error), 3)
        self.assertLess(error.max(), 15)

    def test_a_fitting_standing_on_the_sand_does_not_lift_the_line(self):
        line = sand_line.trace_sand_line(tank_frame(sloped, fitting=(600, 690, 950)))

        self.assertLess(abs(float(sand_line.line_y_at(line, 645)) - 1050), 10)

    def test_ends_of_the_line_extend_past_the_tank(self):
        line = pd.DataFrame({"x": [200, 1380], "y": [1050.0, 900.0]})

        self.assertEqual(list(sand_line.line_y_at(line, [0, 1919])), [1050.0, 900.0])


class SandZoneTests(unittest.TestCase):
    def test_zone_boundaries(self):
        zones = sand_line.zone_for_height([-5, 0, 1, sand_line.NEAR_SURFACE_PX, sand_line.NEAR_SURFACE_PX + 1, np.nan])

        self.assertEqual(list(zones), ["sand", "sand", "near_surface", "near_surface", "water", ""])

    def test_add_sand_zone_uses_each_nights_line(self):
        lines = {
            "20261201": pd.DataFrame({"x": [200, 1380], "y": [1000.0, 1000.0]}),
            "20261202": pd.DataFrame({"x": [200, 1380], "y": [900.0, 900.0]}),
        }
        pulses = pd.DataFrame(
            {
                "night": ["20261201", "20261202", "20261203"],
                "box_x0": [500, 500, 500],
                "box_x1": [520, 520, 520],
                "box_y0": [940, 940, 940],
                "box_y1": [960, 960, 960],
            }
        )
        result = sand_line.add_sand_zone(pulses, lines)

        self.assertEqual(list(result["height_above_sand_px"].iloc[:2]), [50.0, -50.0])
        self.assertEqual(list(result["sand_zone"]), ["water", "sand", ""])

    def test_repeated_index_labels_do_not_misplace_heights(self):
        lines = {"20261201": pd.DataFrame({"x": [200, 1380], "y": [1000.0, 1000.0]})}
        pulses = pd.DataFrame(
            {"night": ["20261201", "20261202"], "box_x0": [500, 500], "box_x1": [520, 520],
             "box_y0": [940, 1040], "box_y1": [960, 1060]},
            index=[0, 0],
        )
        result = sand_line.add_sand_zone(pulses, lines)

        self.assertEqual(result["height_above_sand_px"].iloc[0], 50.0)
        self.assertTrue(np.isnan(result["height_above_sand_px"].iloc[1]))
        self.assertEqual(list(result["sand_zone"]), ["water", ""])


class EnsureSandLinesTests(unittest.TestCase):
    def test_traces_once_and_reuses_the_saved_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            night_dir = root / "videos" / "20261201"
            night_dir.mkdir(parents=True)
            writer = cv2.VideoWriter(str(night_dir / "a.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 1.0, (1920, 1080))
            frame = cv2.cvtColor(tank_frame(sloped), cv2.COLOR_GRAY2BGR)
            for _ in range(40):
                writer.write(frame)
            writer.release()

            messages = []
            lines = sand_line.ensure_sand_lines(root / "out", root / "videos", ["20261201", "20261202"], progress=messages.append)
            self.assertIn("20261201", lines)
            self.assertNotIn("20261202", lines)
            self.assertTrue((root / "out" / "sand_line" / "20261201_sand_line.jpg").is_file())

            messages.clear()
            again = sand_line.ensure_sand_lines(root / "out", root / "videos", ["20261201"], progress=messages.append)
            self.assertEqual(messages, [])
            pd.testing.assert_frame_equal(again["20261201"], lines["20261201"], check_dtype=False)


if __name__ == "__main__":
    unittest.main()
