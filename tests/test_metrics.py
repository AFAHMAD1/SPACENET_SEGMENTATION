import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from segmentation_metrics import cm_of, metrics, paired_bootstrap


class MetricTests(unittest.TestCase):
    def test_ignore_pixels_and_class_metrics(self):
        gt = np.array([[0, 1], [2, 255]], dtype="uint8")
        pred = np.array([[0, 2], [2, 1]], dtype="uint8")
        cm = cm_of(pred, gt)
        self.assertEqual(cm.sum(), 3)
        m = metrics(cm)
        self.assertAlmostEqual(m["IoU_land"], 1)
        self.assertAlmostEqual(m["IoU_road"], 0)
        self.assertAlmostEqual(m["IoU_building"], .5)
        self.assertAlmostEqual(m["mIoU"], .5)
        self.assertAlmostEqual(m["pixel_acc"], 2 / 3)
        with self.assertRaises(ValueError):
            cm_of(pred, np.full_like(gt, 9))

    def test_identical_models_have_exact_zero_paired_intervals(self):
        cm = np.array([[[9, 1, 0], [2, 4, 0], [0, 1, 3]],
                       [[3, 1, 1], [0, 3, 0], [0, 0, 6]]])
        runs = np.stack([cm, cm * 2, cm * 3])
        result = paired_bootstrap(runs, runs, 1000)
        for r in result:
            self.assertEqual((r["delta"], r["ci95_low"], r["ci95_high"]), (0, 0, 0))
            self.assertFalse(r["significant"])
            self.assertEqual(r["finite_resamples"], 1000)

    def test_clear_difference_and_swapped_direction(self):
        good = np.tile(np.eye(3, dtype=int) * 10, (3, 4, 1, 1))
        poor = np.tile(np.ones((3, 3), dtype=int) * 10, (3, 4, 1, 1))
        positive = paired_bootstrap(good, poor, 40)
        negative = paired_bootstrap(poor, good, 40)
        for a, b in zip(positive, negative):
            self.assertAlmostEqual(a["delta"], -b["delta"])
            self.assertTrue(a["significant"])
            self.assertGreater(a["ci95_low"], 0)
            self.assertLess(b["ci95_high"], 0)

    def test_bootstrap_rejects_unaligned_runs(self):
        with self.assertRaises(ValueError):
            paired_bootstrap(np.zeros((3, 2, 3, 3)), np.zeros((3, 3, 3, 3)))


if __name__ == "__main__":
    unittest.main()
