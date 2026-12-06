"""Choose, for each architecture, the training seed with the highest VALIDATION mIoU.

The demo and the qualitative external test need one checkpoint per model. The choice uses only
the val_miou stored in the checkpoint at training time; the test set (or any test score) is
never consulted. Ties go to the lowest seed.
"""
from pathlib import Path

import evaluate


def select_best_validation(runs_dir, model, data_dir):
    """Return (model, checkpoint, seed) for the best-validation main-experiment run of `model`."""
    run_dirs = sorted(Path(runs_dir, "main", model).glob("seed_*"))
    if not run_dirs:
        raise FileNotFoundError(f"No main-experiment runs for {model} in {runs_dir}")
    best = None
    for run_dir in run_dirs:
        net, ckpt = evaluate.load_model(model, run_dir, data_dir)  # validates protocol, dataset, not smoke
        if ckpt["experiment"] != "main":
            raise ValueError(f"Not a main-experiment checkpoint: {run_dir}")
        key = (float(ckpt["val_miou"]), -int(ckpt["seed"]))
        if best is None or key > best[0]:
            best = (key, net, ckpt)
    return best[1], best[2], int(best[2]["seed"])
