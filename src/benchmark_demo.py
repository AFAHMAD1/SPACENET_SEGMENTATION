"""Measure the actual three-model CPU demo callback; model loading is excluded."""
import argparse
import json
import platform
from pathlib import Path

import torch

import config as C
from demo_runtime import DemoRuntime


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--runs_dir", type=Path, default=C.ROOT / "runs")
    ap.add_argument("--tiles", type=int, default=10)
    ap.add_argument("--out", type=Path, default=C.ROOT / "results" / "final" / "demo_benchmark.json")
    ap.add_argument("--allow_smoke", action="store_true", help="PIPELINE TEST ONLY: accept smoke checkpoints")
    a = ap.parse_args()
    import evaluate
    evaluate.ALLOW_SMOKE = a.allow_smoke
    if a.tiles < 1:
        ap.error("--tiles must be positive")
    runtime = DemoRuntime(a.data_dir, a.runs_dir)  # best-validation seed per model
    runtime.run_tile(runtime.test_ids[0])  # warm-up
    timings = [{"tile_id": tid, "seconds": runtime.run_tile(tid)[-1]} for tid in runtime.test_ids[:a.tiles]]
    report = {"smoke_test": a.allow_smoke, "device": "cpu", "cpu": platform.processor(), "torch_threads": torch.get_num_threads(),
              "checkpoint_selection": runtime.selection,
              "includes": "file reads, crop, three models, overlays and metric texts",
              "excludes": "model loading, browser rendering and network transfer",
              "warmup_calls": 1, "timings": timings,
              "mean_seconds": sum(r["seconds"] for r in timings) / len(timings),
              "max_seconds": max(r["seconds"] for r in timings),
              "under_10_seconds_all_measured_tiles": all(r["seconds"] < 10 for r in timings)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
