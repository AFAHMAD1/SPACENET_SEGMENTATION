import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments import matrix
from spatial_split import distance, random_ablation, spatial_split, verify_separation


def grid():
    return [{"tile_id": f"tile_{x:02}_{y:02}", "xmin": x * 200.0, "xmax": (x + 1) * 200.0,
             "ymin": y * 200.0, "ymax": (y + 1) * 200.0} for x in range(30) for y in range(20)]


class SpatialTests(unittest.TestCase):
    def test_block_integrity_buffer_and_coordinate_verification(self):
        rows, report = spatial_split(grid())
        blocks = {}
        for r in rows:
            blocks.setdefault(r["block_id"], set()).add(r["assigned_split"])
        self.assertTrue(all(len(s) == 1 for s in blocks.values()))
        self.assertGreater(report["counts"]["buffer"], 0)
        self.assertGreaterEqual(sum(report["counts"][s] for s in ("train", "val", "test")), 500)
        self.assertGreater(verify_separation(rows, 30), 30)
        self.assertEqual((rows, report), spatial_split(list(reversed(grid()))))

    def test_touching_and_diagonal_neighbours_are_rejected(self):
        a = dict(tile_id="a", xmin=0, ymin=0, xmax=200, ymax=200, split="train")
        b = dict(tile_id="b", xmin=200, ymin=200, xmax=400, ymax=400, split="test")
        self.assertEqual(distance(a, b), 0)
        with self.assertRaises(ValueError):
            verify_separation([a, b], 30)

    def test_random_ablation_is_fully_random_70_15_15_of_block_split_tiles(self):
        reference, _ = spatial_split(grid())
        ablation = random_ablation(grid(), reference)
        pool = {r["tile_id"] for r in reference if r["split"] in ("train", "val", "test")}
        used = [r for r in ablation if r["split"] in ("train", "val", "test")]
        self.assertEqual(pool, {r["tile_id"] for r in used})  # same tiles as the block split
        n = len(pool)
        counts = {s: sum(r["split"] == s for r in used) for s in ("train", "val", "test")}
        self.assertEqual(counts["train"], round(0.70 * n))
        self.assertEqual(counts["val"], round(0.15 * n))
        self.assertEqual(counts["test"], n - counts["train"] - counts["val"])
        # its own random test set, not the spatial one
        self.assertNotEqual({r["tile_id"] for r in reference if r["split"] == "test"},
                            {r["tile_id"] for r in ablation if r["split"] == "test"})
        self.assertEqual(ablation, random_ablation(grid(), reference))  # seed 42 reproducible
        with self.assertRaises(ValueError):
            verify_separation(ablation, 30)

    def test_rejects_missing_blocks_duplicate_ids_and_bad_coordinates(self):
        with self.assertRaises(ValueError):
            spatial_split(grid()[:1])
        with self.assertRaises(ValueError):
            spatial_split(grid() + grid()[:1])
        bad = grid()
        bad[0]["xmin"] = float("nan")
        with self.assertRaises(ValueError):
            spatial_split(bad)

    def test_experiment_matrix_has_nine_main_and_nine_ablation_runs(self):
        runs = matrix()
        self.assertEqual(len(runs), 18)
        self.assertEqual(len(set((e, m, s) for e, m, s, _, _ in runs)), 18)
        self.assertEqual(Counter(e for e, _, _, _, _ in runs),
                         {"main": 9, "scratch": 3, "ce_only": 3, "random_split": 3})
        self.assertEqual(matrix("main"), runs[:9])


if __name__ == "__main__":
    unittest.main()
