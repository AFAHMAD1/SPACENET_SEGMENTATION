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
import train
from evaluate import load_model
from inference import segment, starts
from modeling import build_model
from provenance import active_tile_ids, checksums, sha256


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_all_architectures_produce_three_class_logits(self):
        with torch.no_grad():
            for name in ("unet", "deeplabv3plus", "segformer"):
                model = build_model(name).eval()
                result = model(torch.randn(1, 3, 64, 64))
                self.assertEqual(tuple(result.shape), (1, 3, 64, 64))

    def test_ignored_pixels_do_not_change_combined_loss(self):
        logits = torch.randn(2, 3, 16, 16)
        target = torch.randint(0, 3, (2, 16, 16))
        target[:, :4, :] = 255
        changed = logits.clone()
        changed[:, :, :4, :] = torch.randn_like(changed[:, :, :4, :]) * 50
        criterion = train.CombinedLoss()
        self.assertTrue(torch.allclose(criterion(logits, target), criterion(changed, target)))

    def test_window_stitching_padding_and_normalization(self):
        class ConstantModel(torch.nn.Module):
            def forward(self, x):
                out = torch.zeros(x.size(0), 3, x.size(2), x.size(3))
                out[:, 1] = 10
                return out
        for h, w in ((20, 30), (512, 512), (650, 900)):
            result, count = segment(ConstantModel().eval(), np.zeros((h, w, 3), dtype="uint8"))
            self.assertEqual(result.shape, (h, w))
            self.assertTrue((result == 1).all())
            self.assertGreaterEqual(count, 1)
        self.assertEqual(starts(512), [0])
        self.assertEqual(starts(650), [0, 138])

    def test_augmentation_differs_across_workers_and_is_reproducible(self):
        """num_workers=2: 16 consecutive samples of ONE identical tile are all distinct, every
        epoch differs, and two loaders with the same seed give the same first batches."""
        with tempfile.TemporaryDirectory() as folder:
            data = Path(folder)
            (data / "images").mkdir()
            (data / "masks").mkdir()
            image = np.random.default_rng(0).integers(0, 256, (650, 650, 3), dtype="uint8")
            mask = np.random.default_rng(1).integers(0, 3, (650, 650), dtype="uint8")
            rows = []
            for i in range(16):
                Image.fromarray(image).save(data / "images" / f"t{i:02}.png")
                Image.fromarray(mask).save(data / "masks" / f"t{i:02}.png")
                rows.append({"tile_id": f"t{i:02}", "split": "train"})
            pd.DataFrame(rows).to_csv(data / "splits.csv", index=False)
            (data / "manifest.json").write_text(json.dumps({"checksums": checksums(data, active_tile_ids(data))}))

            def epochs(seed, n=2):
                loader = train.make_train_loader(dataset.SpaceNetDataset("train", data_dir=data, seed=seed),
                                                 batch_size=1, num_workers=2, seed=seed)
                return [[(x.numpy().tobytes(), y.numpy().tobytes()) for x, y in loader] for _ in range(n)]

            first, second = epochs(42), epochs(42)
            self.assertEqual(len(first[0]), 16)
            self.assertEqual(len(set(first[0])), 16)  # all 16 augmented samples distinct
            self.assertTrue(set(first[0]).isdisjoint(first[1]))  # new randomness every epoch
            self.assertEqual(first, second)  # same seed -> identical batches
            self.assertNotEqual(first[0][0], epochs(43, 1)[0][0])

    def test_environment_snapshot_survives_missing_pip(self):
        with patch.object(train.subprocess, "run", side_effect=FileNotFoundError("no pip")):
            text = train.environment_snapshot()
        self.assertTrue(text.startswith("# pip freeze unavailable (FileNotFoundError)"))
        self.assertIn("torch==", text)

    def test_one_real_optimizer_epoch_small_dataset_and_checkpoint_protection(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            data, out = root / "data", root / "run"
            (data / "images").mkdir(parents=True)
            (data / "masks").mkdir()
            rows = []
            rng = np.random.default_rng(42)
            for split, count in (("train", 4), ("val", 2), ("test", 2)):
                for i in range(count):
                    tid = f"{split}_{i}"
                    rows.append({"tile_id": tid, "split": split})
                    Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype="uint8")).save(data / "images" / f"{tid}.png")
                    Image.fromarray(rng.integers(0, 3, (64, 64), dtype="uint8")).save(data / "masks" / f"{tid}.png")
            pd.DataFrame(rows).to_csv(data / "splits.csv", index=False)
            (data / "stretch.json").write_text('{}')
            (data / "manifest.json").write_text(json.dumps({
                "protocol": C.PROTOCOL_VERSION, "method": "spatial",
                "files": {name: sha256(data / name) for name in ("splits.csv", "stretch.json")},
                "checksums": checksums(data, active_tile_ids(data))}))
            args = ["train.py", "--model", "unet", "--experiment", "scratch", "--encoder_weights", "none",
                    "--data_dir", str(data), "--out_dir", str(out), "--epochs", "1", "--limit", "4"]
            with patch.object(dataset, "CROP", 64), patch.object(sys, "argv", args):
                train.main()  # default batch 8 must adapt to four available tiles
                with self.assertRaises(FileExistsError):
                    train.main()
            self.assertTrue((out / "models" / "scratch_unet_seed42_best.pth").exists())
            with self.assertRaisesRegex(ValueError, "Smoke-test"):
                load_model("unet", out, data)
            model, checkpoint = load_model("unet", out, data, allow_smoke=True)
            self.assertTrue(checkpoint["smoke_test"])
            self.assertEqual(checkpoint["epoch"], 1)
            log = pd.read_csv(out / "results" / "scratch_unet_seed42_log.csv")
            self.assertTrue(np.isfinite(log.train_loss).all())


if __name__ == "__main__":
    unittest.main()
