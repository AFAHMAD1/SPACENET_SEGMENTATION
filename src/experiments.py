"""Run the proposal matrix, with one directory per experiment/model/seed."""
import argparse
import shlex
import subprocess
import sys
from pathlib import Path

import config as C


def matrix(group="all", seeds=C.TRAIN_SEEDS, ablation_seeds=C.ABLATION_SEEDS):
    """(experiment, model, seed, encoder_weights, loss) for every run; ablations use ablation_seeds."""
    runs = []
    if group in ("all", "main"):
        for model in ("unet", "deeplabv3plus", "segformer"):
            runs.extend(("main", model, s, "imagenet", "ce_dice") for s in seeds)
    if group in ("all", "ablations"):
        for experiment, weights, loss in (("scratch", "none", "ce_dice"),
                                          ("ce_only", "imagenet", "ce"),
                                          ("random_split", "imagenet", "ce_dice")):
            runs.extend((experiment, "unet", s, weights, loss) for s in ablation_seeds)
    return runs


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--group", choices=("all", "main", "ablations"), default="all")
    ap.add_argument("--data_dir", type=Path, default=C.ROOT / "data")
    ap.add_argument("--random_data_dir", type=Path, default=C.ROOT / "data_random")
    ap.add_argument("--runs_dir", type=Path, default=C.ROOT / "runs")
    ap.add_argument("--seeds", nargs="+", type=int, default=list(C.TRAIN_SEEDS))
    ap.add_argument("--ablation_seeds", nargs="+", type=int, default=list(C.ABLATION_SEEDS))
    ap.add_argument("--epochs", type=int, default=C.MAX_EPOCHS)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    if len(set(a.seeds)) != len(a.seeds) or not set(a.ablation_seeds) <= set(a.seeds):
        ap.error("Seeds must be unique and --ablation_seeds a subset of --seeds")
    for experiment, model, seed, weights, loss in matrix(a.group, a.seeds, a.ablation_seeds):
        data = a.random_data_dir if experiment == "random_split" else a.data_dir
        out = a.runs_dir / experiment / model / f"seed_{seed}"
        cmd = [sys.executable, str(Path(__file__).with_name("train.py")), "--model", model,
               "--experiment", experiment, "--seed", str(seed), "--encoder_weights", weights,
               "--loss", loss, "--data_dir", str(data.resolve()), "--out_dir", str(out.resolve()),
               "--epochs", str(a.epochs), "--num_workers", str(a.num_workers)]
        print(shlex.join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
