"""Stale or swapped images/masks must be detected before training, evaluation or the demo use them."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C
import dataset
import seal_dataset
from provenance import active_tile_ids, checksums, sha256, verify_files


def make_dataset(root, n=20, with_checksums=True):
    data = Path(root)
    (data / "images").mkdir(parents=True)
    (data / "masks").mkdir()
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        tid = f"t{i:02}"
        rows.append({"tile_id": tid, "split": ("train", "val", "test")[i % 3]})
        Image.fromarray(rng.integers(0, 256, (64, 64, 3), dtype="uint8")).save(data / "images" / f"{tid}.png")
        Image.fromarray(rng.integers(0, 3, (64, 64), dtype="uint8")).save(data / "masks" / f"{tid}.png")
    rows.append({"tile_id": "buffer_tile", "split": "buffer"})  # listed, but has no files
    pd.DataFrame(rows).to_csv(data / "splits.csv", index=False)
    (data / "stretch.json").write_text("{}")
    manifest = {"protocol": C.PROTOCOL_VERSION, "method": "spatial",
                "files": {s: sha256(data / s) for s in ("splits.csv", "stretch.json")}}
    if with_checksums:
        manifest["checksums"] = checksums(data, active_tile_ids(data))
    (data / "manifest.json").write_text(json.dumps(manifest))
    return data


def stale_copy(path, seed=1):
    """Overwrite a PNG with different content of exactly the same byte size (worst case for size checks)."""
    size = path.stat().st_size
    raw = bytearray(path.read_bytes())
    raw[size // 2] = (raw[size // 2] + 1) % 256  # one byte flipped inside the compressed data
    path.write_bytes(bytes(raw))
    assert path.stat().st_size == size


class ProvenanceTests(unittest.TestCase):
    def test_clean_dataset_passes_fast_and_full_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            data = make_dataset(folder)
            self.assertEqual(verify_files(data), 2 * 16)
            self.assertEqual(verify_files(data, full=True), 2 * 20)
            self.assertEqual(len(dataset.SpaceNetDataset("train", data_dir=data)), 7)

    def test_stale_images_are_refused_by_loader_and_full_check(self):
        with tempfile.TemporaryDirectory() as folder:
            data = make_dataset(folder)
            # a different-size image (e.g. made with another stretch): caught by the fast check
            Image.fromarray(np.zeros((64, 64, 3), dtype="uint8")).save(data / "images" / "t03.png")
            with self.assertRaisesRegex(ValueError, "Stale or modified"):
                dataset.SpaceNetDataset("train", data_dir=data)
        with tempfile.TemporaryDirectory() as folder:
            data = make_dataset(folder)
            # same size, different bytes, in EVERY image: the fast sample check must catch it
            for p in (data / "images").glob("*.png"):
                stale_copy(p)
            with self.assertRaisesRegex(ValueError, "content mismatch"):
                dataset.SpaceNetDataset("val", data_dir=data)
        with tempfile.TemporaryDirectory() as folder:
            data = make_dataset(folder)
            # a single same-size change anywhere is caught by the full check (used by evaluate.py)
            ids = active_tile_ids(data)
            sampled = set(sorted(ids, key=lambda t: __import__("hashlib").sha256(t.encode()).hexdigest())[:16])
            unsampled = next(t for t in ids if t not in sampled)
            stale_copy(data / "masks" / f"{unsampled}.png")
            verify_files(data)  # outside the fast sample
            with self.assertRaisesRegex(ValueError, f"content mismatch masks/{unsampled}"):
                verify_files(data, full=True)

    def test_missing_files_and_missing_checksums_are_refused(self):
        with tempfile.TemporaryDirectory() as folder:
            data = make_dataset(folder)
            (data / "masks" / "t05.png").unlink()
            with self.assertRaisesRegex(ValueError, "missing masks/t05.png"):
                verify_files(data)
        with tempfile.TemporaryDirectory() as folder:
            data = make_dataset(folder, with_checksums=False)
            with self.assertRaisesRegex(ValueError, "no image/mask checksums"):
                dataset.SpaceNetDataset("train", data_dir=data)

    def test_seal_requires_files_to_match_a_regeneration(self):
        with tempfile.TemporaryDirectory() as folder:
            data = make_dataset(Path(folder) / "data", with_checksums=False)

            def regenerate_from(source):
                def run(keep_ids, stretch, out_dir):  # stands in for make_masks.run from raw data
                    for kind in ("images", "masks"):
                        (Path(out_dir) / kind).mkdir(parents=True, exist_ok=True)
                        for tid in keep_ids:
                            (Path(out_dir) / kind / f"{tid}.png").write_bytes((source / kind / f"{tid}.png").read_bytes())
                return run

            fresh = Path(folder) / "fresh"
            for kind in ("images", "masks"):
                (fresh / kind).mkdir(parents=True)
                for p in (data / kind).glob("*.png"):
                    (fresh / kind / p.name).write_bytes(p.read_bytes())
            stale_copy(data / "images" / "t00.png")  # the files on disk are stale
            with patch.object(seal_dataset.make_masks, "run", side_effect=regenerate_from(fresh)):
                with self.assertRaisesRegex(ValueError, "do not match a regeneration"):
                    seal_dataset.seal(data, sample=20)
            (data / "images" / "t00.png").write_bytes((fresh / "images" / "t00.png").read_bytes())
            before = sha256(data / "manifest.json")
            with patch.object(seal_dataset.make_masks, "run", side_effect=regenerate_from(fresh)):
                seal_dataset.seal(data, sample=20)
                with self.assertRaisesRegex(ValueError, "already sealed"):
                    seal_dataset.seal(data, sample=20)
            manifest = json.loads((data / "manifest.json").read_text())
            self.assertEqual(manifest["checksums_sealed"]["manifest_sha256_before"], before)
            self.assertEqual(verify_files(data, full=True), 40)


if __name__ == "__main__":
    unittest.main()
