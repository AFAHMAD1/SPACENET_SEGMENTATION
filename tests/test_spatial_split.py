import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experiments import matrix
import numpy as np

from spatial_split import apply_buffer, distance, label_score, random_ablation, spatial_split, stratified_split, verify_separation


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

    def test_stratified_split_whole_blocks_buffer_and_label_score(self):
        rows = grid()
        rng = np.random.default_rng(0)
        counts = {r["tile_id"]: rng.integers(1, 1000, 3) for r in rows}
        result, report = stratified_split(rows, counts, 1000, n_trials=50, min_tiles=300)
        self.assertEqual((result, report), stratified_split(list(reversed(rows)), counts, 1000,
                                                           n_trials=50, min_tiles=300))  # seed 42 reproducible
        blocks = {}
        for r in result:
            blocks.setdefault(r["block_id"], set()).add(r["assigned_split"])
        self.assertTrue(all(len(v) == 1 for v in blocks.values()))  # whole blocks
        self.assertGreater(verify_separation(result, 30), 30)  # no cross-split tiles within the buffer
        active = [r for r in result if r["split"] != "buffer"]
        self.assertGreaterEqual(len(active), 300)
        code = {"train": 0, "val": 1, "test": 2, "buffer": -1}
        split = np.array([code[r["split"]] for r in result])
        matrix = np.array([counts[r["tile_id"]] for r in result], dtype=float)
        self.assertAlmostEqual(label_score(split, matrix)[0], report["score"])
        # every other valid trial scores at least as badly: compare with a smaller search
        _, fewer = stratified_split(rows, counts, 1000, n_trials=5, min_tiles=300)
        self.assertLessEqual(report["score"], fewer["score"])
        with self.assertRaises(ValueError):
            stratified_split(rows, counts, 1000, n_trials=20, min_tiles=601)

    def test_one_sided_buffer_removes_train_before_val_before_test(self):
        # a chain of touching tiles: train - val - test - train
        close = np.array([[0, 1], [1, 2], [2, 3]])
        self.assertEqual(apply_buffer(np.array([0, 1, 2, 0]), close, "one_sided").tolist(), [-1, -1, 2, -1])
        self.assertEqual(apply_buffer(np.array([0, 1, 2, 0]), close, "two_sided").tolist(), [-1, -1, -1, -1])
        self.assertEqual(apply_buffer(np.array([1, 1, 2, 2]), close, "one_sided").tolist(), [1, -1, 2, 2])

    def test_compact_one_sided_search_keeps_more_tiles_and_whole_blocks(self):
        rows = grid()
        rng = np.random.default_rng(0)
        counts = {r["tile_id"]: rng.integers(1, 1000, 3) for r in rows}
        kept = {}
        for layout in ("scattered", "compact"):
            result, report = stratified_split(rows, counts, 600, n_trials=40, min_tiles=300,
                                              layout=layout, buffer_rule="one_sided")
            self.assertGreater(verify_separation(result, 30), 30)
            blocks = {}
            for r in result:
                blocks.setdefault(r["block_id"], set()).add(r["assigned_split"])
            self.assertTrue(all(len(v) == 1 for v in blocks.values()))
            # one-sided: a removed tile is never a test tile
            self.assertFalse(any(r["split"] == "buffer" and r["assigned_split"] == "test" for r in result))
            kept[layout] = sum(r["split"] != "buffer" for r in result)
            self.assertEqual(report["layout"], layout)
        self.assertGreater(kept["compact"], kept["scattered"])

    def test_rejects_missing_blocks_duplicate_ids_and_bad_coordinates(self):
        with self.assertRaises(ValueError):
            spatial_split(grid()[:1])
        with self.assertRaises(ValueError):
            spatial_split(grid() + grid()[:1])
        bad = grid()
        bad[0]["xmin"] = float("nan")
        with self.assertRaises(ValueError):
            spatial_split(bad)

    def test_experiment_matrix_has_nine_main_and_three_ablation_runs(self):
        runs = matrix()
        self.assertEqual(len(runs), 12)
        self.assertEqual(len(set((e, m, s) for e, m, s, _, _ in runs)), 12)
        self.assertEqual(Counter(e for e, _, _, _, _ in runs),
                         {"main": 9, "scratch": 1, "ce_only": 1, "random_split": 1})
        self.assertEqual({s for e, _, s, _, _ in runs if e != "main"}, {42})
        self.assertEqual(len(matrix(ablation_seeds=(42, 43, 44))), 18)
        self.assertEqual(matrix("main"), runs[:9])


if __name__ == "__main__":
    unittest.main()
