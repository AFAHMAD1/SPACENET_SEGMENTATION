"""A real miniature geospatial build: raw TIFF/GeoJSON -> both prepared datasets."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import config as C
import check_masks
from build_dataset import prepare
from provenance import dataset_identity, verify_files
from make_masks import percentile_stretch
from spatial_split import verify_separation


class PreparationTests(unittest.TestCase):
    def test_real_build_fits_training_only_and_matches_random_test(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            raw = root / "raw"
            rgb = raw / "sn2"
            buildings = raw / "buildings"
            roads = raw / "roads"
            footprint = raw / "AOI_3_Paris" / "PS-RGB"
            for d in (rgb, buildings, roads, footprint):
                d.mkdir(parents=True)
            rows = [{"tile_id": f"tile_{x:02}_{y:02}", "xmin": 500000 + x * 200.0,
                     "xmax": 500000 + (x + 1) * 200.0, "ymin": 4490000 + y * 200.0,
                     "ymax": 4490000 + (y + 1) * 200.0} for x in range(30) for y in range(20)]
            crs = {"type": "name", "properties": {"name": "EPSG:32631"}}

            def geojson(path, features):
                path.write_text(json.dumps({"type": "FeatureCollection", "crs": crs, "features": features}), encoding="utf-8")

            for k, row in enumerate(rows):
                base = 1000 + 100 * k  # every tile has its own brightness, so the fit set is identifiable
                pixels = (np.arange(192).reshape(3, 8, 8) + base).astype("uint16")
                with rasterio.open(rgb / f"{row['tile_id']}.tif", "w", driver="GTiff", count=3,
                                   width=8, height=8, dtype="uint16", crs=C.METRIC_CRS,
                                   transform=from_bounds(row["xmin"], row["ymin"], row["xmax"], row["ymax"], 8, 8)) as dst:
                    dst.write(pixels)
                x, y = row["xmin"] + 40, row["ymin"] + 40
                geojson(buildings / f"buildings_{row['tile_id']}.geojson", [{
                    "type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": [
                        [[x, y], [x+75, y], [x+75, y+75], [x, y+75], [x, y]]]} }])
            geojson(roads / "roads.geojson", [{"type": "Feature", "properties": {"lane_number": 2},
                    "geometry": {"type": "LineString", "coordinates": [[500000, 4490100], [506000, 4490100]]}}])
            with rasterio.open(footprint / "coverage.tif", "w", driver="GTiff", count=1,
                               width=1, height=1, dtype="uint8", crs=C.METRIC_CRS,
                               transform=from_bounds(500000, 4490000, 506000, 4494000, 1, 1)) as dst:
                dst.write(np.ones((1, 1, 1), dtype="uint8"))
            main, random = root / "data", root / "random"
            with patch.multiple(C, RAW=raw, RGB_DIR=rgb, BUILDING_DIR=buildings, ROAD_DIR=roads), \
                    patch.object(check_masks, "run"), patch.object(check_masks, "run_no_roads"):
                prepare(main)
                prepare(random, method="random", reference_dir=main)
                with self.assertRaises(FileExistsError):
                    prepare(main)
            a = pd.read_csv(main / "splits.csv")
            train = set(a.query("split == 'train'").tile_id)
            active = set(a.query("split in ('train', 'val', 'test')").tile_id)
            self.assertGreaterEqual(len(active), 500)
            self.assertTrue((a.split == "buffer").any())  # buffer tiles are listed
            self.assertEqual({p.stem for p in (main / "images").glob("*.png")}, active)  # no images for buffer
            assignments = pd.read_csv(main / "split_assignments.csv").to_dict("records")
            self.assertGreater(verify_separation(assignments, C.SPLIT_BUFFER_M), C.SPLIT_BUFFER_M)
            report = json.loads((main / "split_report.json").read_text())
            self.assertEqual((report["layout"], report["buffer_rule"], report["n_trials"]),
                             (C.SPLIT_LAYOUT, C.SPLIT_BUFFER_RULE, C.SPLIT_TRIALS))
            stretch = json.loads((main / "stretch.json").read_text())
            self.assertEqual(set(stretch["train_ids"]), train)
            with patch.object(C, "RGB_DIR", rgb):
                fit_train = percentile_stretch([rgb / f"{t}.tif" for t in sorted(train)])
                fit_all = percentile_stretch([rgb / f"{t}.tif" for t in sorted(active)])
            self.assertTrue(np.allclose(stretch["lo"], fit_train[0]) and np.allclose(stretch["hi"], fit_train[1]))
            self.assertFalse(np.allclose(stretch["hi"], fit_all[1]))  # val/test pixels were not used
            self.assertEqual(verify_files(main, full=True), 2 * len(active))  # build records checksums
            self.assertEqual(verify_files(random, full=True), 2 * len(active))
            self.assertEqual(dataset_identity(main)["method"], "spatial")
            self.assertEqual(dataset_identity(random)["method"], "random")
            b = pd.read_csv(random / "splits.csv")
            # Hp2 ablation: the same tiles, re-split fully at random 70/15/15, with its own test set.
            self.assertEqual(active, set(b.tile_id))
            n = len(b)
            counts = b.split.value_counts().to_dict()
            self.assertEqual(counts["train"], round(0.70 * n))
            self.assertEqual(counts["val"], round(0.15 * n))
            self.assertEqual(counts["test"], n - counts["train"] - counts["val"])
            random_stretch = json.loads((random / "stretch.json").read_text())
            self.assertEqual(set(random_stretch["train_ids"]), set(b.query("split == 'train'").tile_id))
            test_id = sorted(set(a.query("split == 'test'").tile_id) & set(b.tile_id))[0]
            self.assertEqual((main / "masks" / f"{test_id}.png").read_bytes(),
                             (random / "masks" / f"{test_id}.png").read_bytes())
            # Changing the split after fitting must invalidate training provenance.
            with (main / "splits.csv").open("a") as stream:
                stream.write("tampered,train\n")
            with self.assertRaisesRegex(ValueError, "provenance mismatch"):
                dataset_identity(main)


if __name__ == "__main__":
    unittest.main()
