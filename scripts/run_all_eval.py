"""Run the complete evaluation in one command once the Kaggle outputs have arrived.

    python scripts/run_all_eval.py --kaggle_zips spacenet_runs_main.zip spacenet_runs_ablations.zip --region "..."
    python scripts/run_all_eval.py                    # if runs/ is already unpacked

Steps (stops at the first failure):
  0. optional: unpack the Kaggle zips into runs/ (never overwrites a different existing file)
  1. verify all 12 runs: runs/<experiment>/<model>/seed_<N>/models/<prefix>_best.pth,
     results/<prefix>_log.csv and run.json exist, and every log ended (early stopping or last epoch)
  2. evaluate.py: 9 main runs + 3 U-Net ablations -> results/final/ (mean ± SD, paired bootstrap CIs,
     unpaired for the random split, confusion matrices, curves, training time, params, CPU inference
     time, hyperparameters.md, error-analysis figures for 10 test tiles with roads/buildings)
  3. evaluate_external.py: qualitative 4-panel figures for every image in data/external/ (no masks)
  4. benchmark_demo.py: three-model CPU demo latency -> results/final/demo_benchmark.json
  5. report_tables.py: every report table in results/REPORT_TABLES.md
"""
import argparse
import csv
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import config as C  # noqa: E402
from experiments import matrix  # noqa: E402
from provenance import run_prefix  # noqa: E402

IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".tif", ".tiff")


def unpack(zips, runs_dir):
    """Extract runs/... members of the Kaggle zips into runs_dir."""
    for z in zips:
        with zipfile.ZipFile(z) as archive:
            members = [m for m in archive.infolist() if not m.is_dir()]
            for m in members:
                parts = Path(m.filename).parts
                if parts[0] != "runs" or ".." in parts:
                    raise ValueError(f"Unexpected entry in {z}: {m.filename}")
                target = runs_dir.joinpath(*parts[1:])
                data = archive.read(m)
                if target.exists():
                    if target.read_bytes() != data:
                        raise FileExistsError(f"{target} exists with different content; not overwriting")
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
        print(f"unpacked {len(members)} files from {z} -> {runs_dir}")


def verify_runs(runs_dir, seeds, ablation_seeds, allow_smoke):
    problems, rows = [], []
    for experiment, model, seed, _, _ in matrix("all", seeds, ablation_seeds):
        run = runs_dir / experiment / model / f"seed_{seed}"
        prefix = run_prefix(experiment, model, seed)
        ckpt, log, meta = run / "models" / f"{prefix}_best.pth", run / "results" / f"{prefix}_log.csv", run / "run.json"
        missing = [p.relative_to(runs_dir).as_posix() for p in (ckpt, log, meta) if not p.exists()]
        if missing:
            problems.append(f"{experiment}/{model}/seed_{seed}: missing {', '.join(missing)}")
            continue
        extra = sorted(p.name for p in (run / "models").glob("*_best.pth") if p != ckpt)
        if extra:
            problems.append(f"{experiment}/{model}/seed_{seed}: unexpected extra checkpoints {extra}")
        info = json.loads(meta.read_text(encoding="utf-8"))
        args = info["arguments"]
        log_rows = list(csv.DictReader(log.open(encoding="utf-8")))
        if not log_rows:
            problems.append(f"{experiment}/{model}/seed_{seed}: empty log")
            continue
        miou = [float(r["miou"]) for r in log_rows]
        best_epoch = int(log_rows[miou.index(max(miou))]["epoch"])
        last_epoch = int(log_rows[-1]["epoch"])
        ended = last_epoch >= args["epochs"] or last_epoch - best_epoch >= args["patience"]
        if not ended:
            problems.append(f"{experiment}/{model}/seed_{seed}: log stops at epoch {last_epoch} (best {best_epoch}) "
                            "- training was interrupted")
        if info.get("smoke_test") and not allow_smoke:
            problems.append(f"{experiment}/{model}/seed_{seed}: smoke-test run, not a real training run")
        rows.append((f"{experiment}/{model}/seed_{seed}", last_epoch, best_epoch, max(miou),
                     sum(float(r["epoch_time_s"]) for r in log_rows) / 60, ckpt.stat().st_size / 1e6))
    print(f"{'run':34s} {'epochs':>6s} {'best':>5s} {'val mIoU':>9s} {'train min':>10s} {'ckpt MB':>8s}")
    for r in rows:
        print(f"{r[0]:34s} {r[1]:6d} {r[2]:5d} {r[3]:9.4f} {r[4]:10.1f} {r[5]:8.1f}")
    if problems:
        raise SystemExit("Run check FAILED:\n  " + "\n  ".join(problems))
    print(f"all {len(rows)} runs present and finished")
    return len(rows)


def step(name, cmd):
    print(f"\n=== {name}\n{' '.join(str(c) for c in cmd)}", flush=True)
    t0 = time.time()
    proc = subprocess.Popen([str(c) for c in cmd], cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
    if proc.wait() != 0:
        raise SystemExit(f"FAILED: {name} (exit code {proc.returncode})")
    return time.time() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--kaggle_zips", type=Path, nargs="*", default=[], help="spacenet_runs_*.zip from Kaggle")
    ap.add_argument("--runs_dir", type=Path, default=ROOT / "runs")
    ap.add_argument("--data_dir", type=Path, default=ROOT / "data")
    ap.add_argument("--random_data_dir", type=Path, default=ROOT / "data_random")
    ap.add_argument("--results_dir", type=Path, default=ROOT / "results")
    ap.add_argument("--external_images", type=Path, default=ROOT / "data" / "external")
    ap.add_argument("--region", default="", help="where the external images come from (recorded in the output)")
    ap.add_argument("--seeds", type=int, nargs=3, default=list(C.TRAIN_SEEDS))
    ap.add_argument("--ablation_seeds", type=int, nargs="+", default=list(C.ABLATION_SEEDS))
    ap.add_argument("--demo_tiles", type=int, default=10)
    ap.add_argument("--allow_smoke", action="store_true", help="PIPELINE TEST ONLY: accept 1-epoch smoke checkpoints")
    a = ap.parse_args()
    final, external = a.results_dir / "final", a.results_dir / "external"
    for folder in (final, external):  # fail before any long work
        if folder.exists() and any(folder.iterdir()):
            raise SystemExit(f"{folder} is not empty; move it away first (reports and human reviews are never overwritten)")
    images = sorted(p for p in a.external_images.glob("*") if p.suffix.lower() in IMAGE_SUFFIXES
                    and "mask" not in p.stem.lower()) if a.external_images.is_dir() else []
    if not images:
        raise SystemExit(f"No external images in {a.external_images}; add at least five non-Paris images")
    started = time.time()
    if a.kaggle_zips:
        unpack(a.kaggle_zips, a.runs_dir)
    print("\n=== 1. verify checkpoints and logs")
    n_runs = verify_runs(a.runs_dir, a.seeds, a.ablation_seeds, a.allow_smoke)
    smoke = ["--allow_smoke"] if a.allow_smoke else []
    py = sys.executable
    times = {}
    times["evaluate"] = step("2. evaluate.py", [py, ROOT / "src" / "evaluate.py", "--runs_dir", a.runs_dir,
                             "--data_dir", a.data_dir, "--random_data_dir", a.random_data_dir, "--out_dir", final,
                             "--seeds", *a.seeds, "--ablation_seeds", *a.ablation_seeds, *smoke])
    times["external"] = step("3. evaluate_external.py (qualitative)", [py, ROOT / "src" / "evaluate_external.py",
                             "--images_dir", a.external_images, "--runs_dir", a.runs_dir, "--data_dir", a.data_dir,
                             "--out_dir", external, "--region", a.region, *smoke])
    times["benchmark"] = step("4. benchmark_demo.py", [py, ROOT / "src" / "benchmark_demo.py", "--runs_dir", a.runs_dir,
                              "--data_dir", a.data_dir, "--tiles", a.demo_tiles, "--out", final / "demo_benchmark.json",
                              *smoke])
    times["tables"] = step("5. report_tables.py", [py, ROOT / "src" / "report_tables.py", "--final_dir", final,
                           "--external_dir", external, "--out", a.results_dir / "REPORT_TABLES.md"])
    print(f"\nDONE in {(time.time() - started) / 60:.1f} min: {n_runs} runs, {len(images)} external images"
          + (" [SMOKE TEST - NOT RESULTS]" if a.allow_smoke else ""))
    print(f"  {final}/metrics.md, summary.csv, per_run.csv, paired_bootstrap.csv, curves/, predictions/")
    print(f"  {external}/qualitative/   {a.results_dir / 'REPORT_TABLES.md'}")
    print("  Still by hand: fill in predictions/error_analysis.csv (error description, likely cause).")


if __name__ == "__main__":
    main()
