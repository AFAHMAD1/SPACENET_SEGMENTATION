import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import app


class DemoTests(unittest.TestCase):
    def test_interface_builds_without_loading_checkpoints_at_import(self):
        class Runtime:
            test_ids = ["synthetic_tile"]

        demo = app.create_demo(Runtime())
        self.assertIsNotNone(demo)
        demo.close()


    def test_upload_centre_crop_keeps_resolution_and_limits_size(self):
        import numpy as np
        from demo_runtime import MAX_UPLOAD_PX, centre_crop
        big = np.arange(3000 * 2000 * 3, dtype="uint32").reshape(2000, 3000, 3)
        crop = centre_crop(big)
        self.assertEqual(crop.shape, (MAX_UPLOAD_PX, MAX_UPLOAD_PX, 3))
        top, left = (2000 - MAX_UPLOAD_PX) // 2, (3000 - MAX_UPLOAD_PX) // 2
        self.assertTrue((crop == big[top:top + MAX_UPLOAD_PX, left:left + MAX_UPLOAD_PX]).all())
        wide = np.zeros((700, 1600, 3), dtype="uint8")
        self.assertEqual(centre_crop(wide).shape, (700, MAX_UPLOAD_PX, 3))
        small = np.zeros((300, 400, 3), dtype="uint8")
        self.assertIs(centre_crop(small).base, small)  # a view, original size
        self.assertEqual(centre_crop(small).shape, small.shape)


if __name__ == "__main__":
    unittest.main()
