"""Exercise report orchestration with cheap synthetic predictions, not fake science."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C
import dataset
import evaluate
import evaluate_external
from experiments import matrix
from provenance import active_tile_ids, checksums, sha256


class StripeModel(torch.nn.Module):
    def forward(self, x):
        _, _, h, w = x.shape
        labels = (torch.arange(w) * 3 // w).expand(h, w)
        return torch.nn.functional.one_hot(labels, 3).permute(2, 0, 1)[None].float().expand(x.size(0), -1, -1, -1) * 10


class EvaluationTests(unittest.TestCase):
    def test_all_run_reports_bootstrap_and_ten_review_images(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            main, random, runs, out = (root / p for p in ("data", "random", "runs", "reports"))
            for data, method in ((main, "spatial"), (random, "random")):
                (data / "images").mkdir(parents=True)
                (data / "masks").mkdir()
                rows = []
                for i in range(12):
                    tid = f"tile_{i:02}"
                    rows.append({"tile_id": tid, "split": "test"})
                    image = np.full((64, 64, 3), 100, dtype="uint8")
                    mask = np.broadcast_to((np.arange(64) * 3 // 64).astype("uint8"), (64, 64))
                    Image.fromarray(image).save(data / "images" / f"{tid}.png")
                    Image.fromarray(mask).save(data / "masks" / f"{tid}.png")
                pd.DataFrame(rows).to_csv(data / "splits.csv", index=False)
                (data / "stretch.json").write_text("{}")
                manifest = {"protocol": C.PROTOCOL_VERSION, "method": method,
                            "files": {s: sha256(data / s) for s in ("splits.csv", "stretch.json")},
                            "checksums": checksums(data, active_tile_ids(data))}
                if method == "random":
                    manifest["split_report"] = {"reference_manifest_sha256": sha256(main / "manifest.json")}
                (data / "manifest.json").write_text(json.dumps(manifest))
            for experiment, model, seed, _, _ in matrix(ablation_seeds=(42, 43, 44)):
                run = runs / experiment / model / f"seed_{seed}"
                (run / "models").mkdir(parents=True)
                (run / "results").mkdir()
                (run / "models" / f"{experiment}_{model}_seed{seed}_best.pth").touch()
                args = dict(epochs=100, batch_size=8, lr=.0003, weight_decay=.0001, patience=10, num_workers=0, limit=None)
                (run / "run.json").write_text(json.dumps({"arguments": args, "smoke_test": False}))
                pd.DataFrame([dict(epoch=1, train_loss=1, val_loss=1, miou=.5, epoch_time_s=90.0)]).to_csv(
                    run / "results" / f"{experiment}_{model}_seed{seed}_log.csv", index=False)

            def fake_load(name, run_dir, data_dir):
                return StripeModel(), {"seed": int(run_dir.name.split("_")[1]),
                                       "experiment": run_dir.parent.parent.name, "epoch": 1, "val_miou": .5}

            args = ["evaluate.py", "--data_dir", str(main), "--random_data_dir", str(random),
                    "--runs_dir", str(runs), "--out_dir", str(out), "--ablation_seeds", "42", "43", "44"]
            with patch.object(sys, "argv", args), patch.object(dataset, "CROP", 32), \
                    patch.object(evaluate, "load_model", side_effect=fake_load):
                evaluate.main()
                with self.assertRaises(FileExistsError):
                    evaluate.main()
            summary = pd.read_csv(out / "summary.csv")
            self.assertEqual(len(summary), 6)
            self.assertTrue((summary.seeds == 3).all())
            self.assertTrue(np.allclose(summary.mIoU_std, 0))
            per_run = pd.read_csv(out / "per_run.csv")
            self.assertEqual(len(per_run), 18)
            self.assertTrue(np.allclose(per_run.train_time_min, 1.5))  # sum of epoch_time_s / 60
            self.assertIn("Training time", (out / "metrics.md").read_text(encoding="utf-8"))
            self.assertTrue((out / "hyperparameters.md").exists())
            diffs = pd.read_csv(out / "paired_bootstrap.csv")
            self.assertEqual(len(diffs), 6 * 15)
            self.assertTrue((diffs.delta == 0).all())
            self.assertTrue((diffs.ci95_low == 0).all())
            self.assertEqual(len(list((out / "predictions").glob("*.png"))), 10)
            self.assertEqual(len(pd.read_csv(out / "predictions" / "error_analysis.csv")), 10)
            provenance = json.loads((out / "evaluation.json").read_text())
            self.assertEqual(provenance["human_error_analysis"], "pending")
            self.assertFalse(provenance["smoke_test"])
            selected = pd.read_csv(out / "predictions" / "error_analysis.csv")
            self.assertEqual(selected.tile_id.nunique(), 10)
            self.assertTrue(((selected.road_pct + selected.building_pct) >= evaluate.MIN_LABELLED_PCT).all())

            # 12-run variant: ablations with seed 42 only, compared with main/unet seed 42.
            out12 = root / "reports12"
            args12 = args[:-5] + [str(out12)]  # default --ablation_seeds = config.ABLATION_SEEDS = (42,)
            with patch.object(sys, "argv", args12), patch.object(dataset, "CROP", 32),                     patch.object(evaluate, "load_model", side_effect=fake_load):
                evaluate.main()
            self.assertEqual(len(pd.read_csv(out12 / "per_run.csv")), 12)
            summary12 = pd.read_csv(out12 / "summary.csv").set_index("experiment")
            self.assertEqual(int(summary12.loc["scratch", "seeds"]), 1)
            self.assertTrue(np.isnan(summary12.loc["scratch", "mIoU_std"]))
            self.assertEqual(int(summary12.loc["main_unet_matched", "seeds"]), 1)
            diffs12 = pd.read_csv(out12 / "paired_bootstrap.csv", dtype={"seeds": str})
            self.assertEqual(set(diffs12[diffs12.A == "scratch/unet"].seeds), {"42"})
            self.assertEqual(set(diffs12[diffs12.A == "main/unet"].seeds), {"42 43 44"})
            self.assertIn("(1 seed)", (out12 / "metrics.md").read_text(encoding="utf-8"))
            import report_tables
            text = report_tables.build(out12, root / "no_external", root / "REPORT_TABLES.md").read_text(encoding="utf-8")
            for heading in ("Table 1. Main comparison", "Table 2. Per-class", "Table 3. Pairwise", "Table 4. U-Net ablations",
                            "Table 5. Efficiency", "Table 6. Training hyperparameters", "Appendix A", "Appendix B"):
                self.assertIn(heading, text)
            self.assertNotIn("SMOKE TEST", text)
            external = root / "external_images"
            external.mkdir()
            manifest = []
            for i in range(5):
                image = np.full((512, 512, 3), 100, dtype="uint8")
                mask = np.broadcast_to((np.arange(512) * 3 // 512).astype("uint8"), (512, 512))
                Image.fromarray(image).save(external / f"image_{i}.png")
                Image.fromarray(mask).save(external / f"mask_{i}.png")
                manifest.append({"tile_id": f"external_{i}", "image_path": f"image_{i}.png",
                                 "mask_path": f"mask_{i}.png", "region": "synthetic non-Paris AOI"})
            # The region declaration must actually exclude the training AOI.
            for row in manifest:
                row["region"] = "Lyon (synthetic test fixture)"
            pd.DataFrame(manifest).to_csv(external / "manifest.csv", index=False)
            external_out = root / "external_reports"
            args = ["evaluate_external.py", "--manifest", str(external / "manifest.csv"),
                    "--runs_dir", str(runs), "--data_dir", str(main),
                    "--in_domain_summary", str(out / "summary.csv"), "--out_dir", str(external_out)]
            with patch.object(sys, "argv", args), patch.object(evaluate_external, "load_model", side_effect=fake_load),                     patch.object(evaluate, "load_model", side_effect=fake_load):
                evaluate_external.main()
            drops = pd.read_csv(external_out / "generalization_drop.csv")
            self.assertEqual(len(drops), 3)
            self.assertTrue(np.allclose(drops.external_mIoU, 1))

            # Qualitative mode: no masks, every image in the folder, one 4-panel figure per image.
            unlabelled = root / "unlabelled"
            unlabelled.mkdir()
            for i, size in enumerate(((300, 400), (700, 900))):
                Image.fromarray(np.full((*size, 3), 90, dtype="uint8")).save(unlabelled / f"city_{i}.jpg")
            Image.fromarray(np.zeros((300, 400), dtype="uint8")).save(unlabelled / "city_0_mask.png")  # skipped
            qualitative_out = root / "qualitative_reports"
            args = ["evaluate_external.py", "--images_dir", str(unlabelled), "--runs_dir", str(runs),
                    "--data_dir", str(main), "--out_dir", str(qualitative_out)]
            with patch.object(sys, "argv", args), patch.object(evaluate, "load_model", side_effect=fake_load),                     patch.object(evaluate_external, "dataset_identity", return_value={}):
                evaluate_external.main()
            figures = sorted(p.name for p in (qualitative_out / "qualitative").glob("*.png"))
            self.assertEqual(figures, ["city_0.png", "city_1.png"])
            record = json.loads((qualitative_out / "qualitative" / "qualitative.json").read_text())
            self.assertEqual({m["seed"] for m in record["checkpoint_selection"].values()}, {42})
            self.assertFalse((qualitative_out / "generalization_drop.csv").exists())

    def test_error_analysis_falls_back_to_most_labelled_tiles(self):
        land = np.zeros((32, 32), dtype="uint8")
        labelled = land.copy()
        labelled[:8] = 1  # 25% road
        weak = land.copy()
        weak[0, :5] = 2  # < 2% building
        targets = [labelled] * 6 + [weak] * 2 + [land] * 4
        _, _, candidates, fallback = evaluate.error_analysis_candidates(targets, n_tiles=10)
        self.assertEqual(candidates, list(range(6)))
        self.assertEqual(len(fallback), 4)
        self.assertEqual(fallback[:2], [6, 7])  # most labelled non-candidates first
        _, _, candidates, fallback = evaluate.error_analysis_candidates([labelled] * 12, n_tiles=10)
        self.assertEqual((len(candidates), fallback), (12, []))

    def test_best_validation_seed_selection_ignores_test_scores(self):
        import run_selection
        val = {42: .40, 43: .55, 44: .55}  # tie between 43 and 44 -> lowest seed

        def fake_load(name, run_dir, data_dir):
            seed = int(run_dir.name.split("_")[1])
            return StripeModel(), {"seed": seed, "experiment": "main", "val_miou": val[seed]}

        with tempfile.TemporaryDirectory() as folder:
            for seed in val:
                (Path(folder) / "main" / "unet" / f"seed_{seed}").mkdir(parents=True)
            with patch.object(evaluate, "load_model", side_effect=fake_load):
                _, ckpt, seed = run_selection.select_best_validation(Path(folder), "unet", None)
        self.assertEqual(seed, 43)
        self.assertEqual(ckpt["val_miou"], .55)


if __name__ == "__main__":
    unittest.main()
