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


if __name__ == "__main__":
    unittest.main()
