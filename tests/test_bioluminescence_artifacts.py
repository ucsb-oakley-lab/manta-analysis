import importlib.util
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


ARTIFACTS_PATH = (
    Path(__file__).resolve().parents[1]
    / "tank-bioluminescence-scan"
    / "artifacts.py"
)
sys.path.insert(0, str(ARTIFACTS_PATH.parent))
spec = importlib.util.spec_from_file_location("bioluminescence_artifacts", ARTIFACTS_PATH)
artifacts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(artifacts)


class ArtifactMaskTests(unittest.TestCase):
    def test_artifact_can_apply_to_multiple_nights_and_selected_videos(self):
        definition = {"nights": ["20261128", "20261129"], "videos": ["camera-a.mp4"]}

        self.assertTrue(artifacts.artifact_applies(definition, "20261128", "/data/camera-a.mp4"))
        self.assertFalse(artifacts.artifact_applies(definition, "20261130", "/data/camera-a.mp4"))
        self.assertFalse(artifacts.artifact_applies(definition, "20261128", "/data/camera-b.mp4"))

    def test_seeded_bright_component_is_segmented_but_distractor_is_not(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8)
        cv2.line(frame, (80, 10), (105, 100), (220, 220, 220), 5)
        cv2.rectangle(frame, (130, 20), (150, 40), (255, 255, 255), -1)
        definition = {
            "roi": [60, 0, 160, 120],
            "threshold": 100,
            "seed_points": [[90, 50]],
            "seed_radius": 10,
            "dilation_pixels": 0,
        }

        mask = artifacts.segment_artifact(frame, definition)

        self.assertGreater(mask[50, 90], 0)
        self.assertEqual(mask[30, 140], 0)

    def test_apply_relabels_only_overlapping_applicable_detection(self):
        detections = pd.DataFrame(
            [
                {"night": "20261128", "video": "camera-a.mp4", "bbox_x": 10, "bbox_y": 10, "bbox_width": 5, "bbox_height": 5, "classification": "uncertain", "classification_reason": "old"},
                {"night": "20261128", "video": "camera-a.mp4", "bbox_x": 40, "bbox_y": 40, "bbox_width": 5, "bbox_height": 5, "classification": "uncertain", "classification_reason": "old"},
                {"night": "20261129", "video": "camera-a.mp4", "bbox_x": 10, "bbox_y": 10, "bbox_width": 5, "bbox_height": 5, "classification": "uncertain", "classification_reason": "old"},
            ]
        )
        registry = {"probe": {"nights": ["20261128"]}}
        mask_dir = Path(self.id().replace(".", "_"))
        mask_dir.mkdir(exist_ok=True)
        try:
            mask = np.zeros((60, 60), dtype=np.uint8)
            mask[8:20, 8:20] = 255
            cv2.imwrite(str(mask_dir / "probe_mask.png"), mask)

            result = artifacts.apply_artifacts(detections, registry, mask_dir, 0.25)
        finally:
            (mask_dir / "probe_mask.png").unlink(missing_ok=True)
            mask_dir.rmdir()

        self.assertEqual(result.loc[0, "classification"], "excluded_artifact")
        self.assertEqual(result.loc[0, "artifact_name"], "probe")
        self.assertEqual(result.loc[1, "classification"], "uncertain")
        self.assertEqual(result.loc[2, "classification"], "uncertain")

    def test_guide_points_bridge_dim_gaps_between_segmented_regions(self):
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        cv2.circle(frame, (20, 20), 5, (220, 220, 220), -1)
        cv2.circle(frame, (80, 80), 5, (220, 220, 220), -1)
        definition = {
            "roi": [0, 0, 100, 100],
            "threshold": 100,
            "seed_points": [[20, 20], [80, 80]],
            "seed_radius": 3,
            "guide_points": [[20, 20], [80, 80]],
            "guide_width": 5,
            "dilation_pixels": 0,
        }

        mask = artifacts.segment_artifact(frame, definition)

        self.assertGreater(mask[50, 50], 0)


if __name__ == "__main__":
    unittest.main()
