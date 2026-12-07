"""CPU inference time per architecture, repeated, for the efficiency table (Table 5).

Each repeat is evaluate.efficiency(): 2 warm-up passes, then the mean of 15 single 512x512
centre-crop forward passes over the first 15 test tiles. Repeats run back to back, interleaved
across models (repeat 1 of every model, then repeat 2, ...) so slow drift affects all models
alike. Reported: mean and SD (ddof = 1) over the repeats. Run it on an otherwise idle machine.

    python src/cpu_benchmark.py                      # -> results/final/cpu_timing.csv and .json
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import config as C
import evaluate
from dataset import SpaceNetDataset
from modeling import NAMES
from run_selection import select_best_validation


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs_dir", type=Path, default=C.ROOT / "runs")
    ap.add_argument("--data_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", type=Path, default=C.ROOT / "results" / "final" / "cpu_timing.csv")
    ap.add_argument("--note", default="", help="machine state, e.g. how idleness was checked")
    a = ap.parse_args()
    if a.repeats < 2:
        ap.error("--repeats must be at least 2 to report an SD")
    torch.set_grad_enabled(False)
    ds = SpaceNetDataset("test", data_dir=a.data_dir)
    models = {}
    for name in NAMES:
        model, ckpt, seed = select_best_validation(a.runs_dir, name, a.data_dir)
        models[name] = (model.eval(), int(seed))
    rows = []
    for repeat in range(1, a.repeats + 1):
        for name, (model, seed) in models.items():
            r = evaluate.efficiency(model, ds)
            rows.append({"model": name, "seed": seed, "repeat": repeat, "params_M": r["params_M"],
                         "cpu_ms_per_image": r["cpu_ms_per_image"]})
            print(f"repeat {repeat} {name:14s} {r['cpu_ms_per_image']:8.1f} ms", flush=True)
    frame = pd.DataFrame(rows)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(a.out, index=False)
    summary = {name: {"seed": int(g.seed.iloc[0]), "params_M": float(g.params_M.iloc[0]),
                      "cpu_ms_mean": float(g.cpu_ms_per_image.mean()),
                      "cpu_ms_sd": float(g.cpu_ms_per_image.std(ddof=1)),
                      "repeats_ms": [float(v) for v in g.cpu_ms_per_image]}
               for name, g in frame.groupby("model", sort=False)}
    a.out.with_suffix(".json").write_text(json.dumps({
        "method": "per repeat: 2 warm-up passes, mean of 15 single 512x512 centre-crop forward passes "
                  "(first 15 test tiles); repeats interleaved across models; SD over repeats, ddof=1",
        "repeats": a.repeats, "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
        "torch": torch.__version__, "measured_at": time.strftime("%Y-%m-%d %H:%M:%S"), "note": a.note,
        "checkpoint_selection": "best validation mIoU per model (main experiment)", "models": summary},
        indent=2) + "\n", encoding="utf-8")
    for name, s in summary.items():
        print(f"{name:14s} {s['cpu_ms_mean']:8.1f} ± {s['cpu_ms_sd']:.1f} ms  ({s['params_M']:.2f} M params, seed {s['seed']})")


if __name__ == "__main__":
    main()
