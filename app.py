"""Gradio demo for main-experiment checkpoints (best validation seed per model)."""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr
import numpy as np

from check_masks import overlay
from demo_runtime import MAX_UPLOAD_PX, DemoRuntime, centre_crop
from modeling import NAMES

LEGEND = """<div style="display:flex;gap:24px;align-items:center;font-size:15px">
<b>Legend:</b>
<span><span style="display:inline-block;width:14px;height:14px;background:#ffff00;border:1px solid #888"></span> road</span>
<span><span style="display:inline-block;width:14px;height:14px;background:#ff0000;border:1px solid #888"></span> building</span>
<span><span style="display:inline-block;width:14px;height:14px;background:transparent;border:1px solid #888"></span> land (no color)</span>
<span><span style="display:inline-block;width:14px;height:14px;background:#808080;border:1px solid #888"></span> no-data (ignored, ground truth only)</span>
</div>"""

INTRO = """# Land / road / building segmentation
Compare U-Net, DeepLabV3+ and SegFormer on a test tile or upload an RGB aerial image.
For each model the demo uses the training seed with the highest **validation** mIoU (never a test score).
Test tiles use a 512 x 512 centre crop. Uploads are processed at their original resolution (no resizing),
but only the central **{max_px} x {max_px} px** (smaller images are used whole; at most 2 x 2 overlapping 512 px windows),
so the three models finish in under ten seconds on a laptop CPU.
Performance outside the Paris training region depends on image resolution and appearance."""

# Test tiles with dense roads and buildings, offered as one-click examples when present in the test split.
EXAMPLE_TILES = ["AOI_3_Paris_img164", "AOI_3_Paris_img1315", "AOI_3_Paris_img1129", "AOI_3_Paris_img1174"]


def create_demo(runtime=None):
    runtime = runtime or DemoRuntime(
        Path(os.environ.get("SPACENET_DATA_DIR", str(ROOT / "data"))),
        Path(os.environ.get("SPACENET_RUNS_DIR", str(ROOT / "runs"))),
    )

    def render(img, gt, overlays, stats, elapsed):
        return [img, gr.Image(value=overlay(img, gt) if gt is not None else None, visible=gt is not None),
                *overlays, *stats, f"Three-model CPU processing: **{elapsed:.2f} s** (browser rendering excluded)."]

    def run_tile(tile_id):
        if not tile_id:
            return [gr.skip()] * 9
        return render(*runtime.run_tile(tile_id))

    def run_upload(pil):
        if pil is None:
            return [gr.skip()] * 9
        start = time.perf_counter()
        full = np.array(pil.convert("RGB"))
        img = centre_crop(full)
        overlays, stats = runtime.predict(img)
        if img.shape != full.shape:
            note = (f"  \n_Processed the central {img.shape[1]} x {img.shape[0]} px of the "
                    f"{full.shape[1]} x {full.shape[0]} px upload._")
            stats = [s + note for s in stats]
        return render(img, None, overlays, stats, time.perf_counter() - start)

    with gr.Blocks(title="SpaceNet Paris segmentation") as demo:
        gr.Markdown(INTRO.format(max_px=MAX_UPLOAD_PX))
        gr.HTML(LEGEND)
        with gr.Row():
            tile = gr.Dropdown(runtime.test_ids, label="Test tile", value=None)
            upload = gr.Image(type="pil", label=f"Upload an aerial image (central {MAX_UPLOAD_PX} px processed)",
                              height=200)
        examples = [[t] for t in EXAMPLE_TILES if t in runtime.test_ids]
        if examples:
            gr.Examples(examples=examples, inputs=tile, label="Example test tiles (dense roads and buildings)")
        with gr.Row():
            orig = gr.Image(label="Original", interactive=False)
            ground_truth = gr.Image(label="Ground truth", interactive=False, visible=False)
        pred_imgs, pred_txt = [], []
        with gr.Row():
            for name in NAMES:
                with gr.Column():
                    pred_imgs.append(gr.Image(label=NAMES[name], interactive=False))
                    pred_txt.append(gr.Markdown())
        latency = gr.Markdown()
        outputs = [orig, ground_truth, *pred_imgs, *pred_txt, latency]
        tile.change(run_tile, tile, outputs, api_name="tile")
        upload.change(run_upload, upload, outputs, api_name="upload")
    return demo


if __name__ == "__main__":
    port = int(os.environ.get("SPACENET_PORT", "7860"))  # override if 7860 is busy
    create_demo().launch(server_name="127.0.0.1", server_port=port)
