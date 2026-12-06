import argparse
import csv
import importlib.metadata
import json
import platform
import subprocess
import sys
import random
import time
from pathlib import Path

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset

import config as C
from dataset import SpaceNetDataset, worker_init_fn
from modeling import NAMES, build_model
from provenance import dataset_identity, run_prefix

NUM_CLASSES = 3


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class CombinedLoss(nn.Module):
    """CrossEntropy + Dice, both ignoring 255."""

    def __init__(self):
        super().__init__()
        self.ce = nn.CrossEntropyLoss(ignore_index=C.IGNORE)
        self.dice = smp.losses.DiceLoss(mode="multiclass", ignore_index=C.IGNORE)

    def forward(self, logits, target):
        return self.ce(logits, target) + self.dice(logits, target)


def confusion_matrix(pred, target):
    valid = target != C.IGNORE
    idx = target[valid] * NUM_CLASSES + pred[valid]
    return torch.bincount(idx, minlength=NUM_CLASSES ** 2).reshape(NUM_CLASSES, NUM_CLASSES).cpu().numpy()


def metrics_from_cm(cm):
    cm = cm.astype("float64")
    tp = np.diag(cm)
    union = cm.sum(0) + cm.sum(1) - tp
    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    return {"iou": iou, "miou": float(np.nanmean(iou)), "acc": float(tp.sum() / max(cm.sum(), 1))}


@torch.no_grad()
def evaluate(model, loader, loss_fn, device):
    model.eval()
    cm, total, n = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype="int64"), 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total += loss_fn(logits, y).item() * x.size(0)
        n += x.size(0)
        cm += confusion_matrix(logits.argmax(1), y)
    return total / n, metrics_from_cm(cm)


def environment_snapshot():
    """pip freeze output; never fatal (some environments have no pip)."""
    try:
        frozen = subprocess.run([sys.executable, "-m", "pip", "freeze"], capture_output=True, text=True,
                                check=True, timeout=120)
        return frozen.stdout
    except (subprocess.SubprocessError, OSError) as error:
        names = sorted(f"{d.metadata['Name']}=={d.version}" for d in importlib.metadata.distributions()
                       if d.metadata["Name"])
        header = f"# pip freeze unavailable ({type(error).__name__}); installed distributions from importlib.metadata:"
        return "\n".join([header, *names]) + "\n"


def make_train_loader(train_ds, batch_size, num_workers, seed, pin_memory=False):
    """Shuffled training loader. Each worker, in each epoch, reseeds the augmentation from
    torch.initial_seed() (= a base seed drawn from the seeded generator + worker id), so workers
    never repeat each other's augmentations and the same --seed reproduces the same batches."""
    g = torch.Generator().manual_seed(seed)
    return DataLoader(train_ds, batch_size, shuffle=True, drop_last=True, num_workers=num_workers,
                      generator=g, pin_memory=pin_memory, worker_init_fn=worker_init_fn,
                      persistent_workers=False)


def make_parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(NAMES))
    ap.add_argument("--encoder_weights", choices=("imagenet", "none"), default="imagenet")
    ap.add_argument("--loss", choices=("ce_dice", "ce"), default="ce_dice")
    ap.add_argument("--experiment", choices=("main", "scratch", "ce_only", "random_split"), default="main")
    ap.add_argument("--data_dir", default=str(C.ROOT / "data"), help="folder with images/, masks/, splits.csv")
    ap.add_argument("--out_dir", default=None, help="default: runs/<experiment>/<model>/seed_<seed>")
    ap.add_argument("--epochs", type=int, default=C.MAX_EPOCHS)
    ap.add_argument("--limit", type=int, default=None, help="use only N tiles per split (for testing)")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=C.SEED)
    return ap


def main():
    ap = make_parser()
    a = ap.parse_args()
    if not 1 <= a.epochs <= C.MAX_EPOCHS or a.batch_size < 2 or a.patience < 1 or a.num_workers < 0:
        ap.error("Use 1..100 epochs, batch_size >=2, patience >=1, num_workers >=0")
    if a.limit is not None and a.limit < 2:
        ap.error("--limit must be >=2")
    identity = dataset_identity(a.data_dir)
    expected = {
        "main": ("spatial", "imagenet", "ce_dice"),
        "scratch": ("spatial", "none", "ce_dice"),
        "ce_only": ("spatial", "imagenet", "ce"),
        "random_split": ("random", "imagenet", "ce_dice"),
    }[a.experiment]
    if (identity["method"], a.encoder_weights, a.loss) != expected:
        ap.error(f"Experiment {a.experiment} requires split/weights/loss={expected}")
    if a.experiment != "main" and a.model != "unet":
        ap.error("Proposal ablations use U-Net only")

    seed_everything(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out_dir) if a.out_dir else C.ROOT / "runs" / a.experiment / a.model / f"seed_{a.seed}"
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Refusing to overwrite an existing run: {out}")
    (out / "models").mkdir(parents=True, exist_ok=True)
    (out / "results").mkdir(parents=True, exist_ok=True)
    prefix = run_prefix(a.experiment, a.model, a.seed)
    ckpt, log_path = out / "models" / f"{prefix}_best.pth", out / "results" / f"{prefix}_log.csv"
    metadata = {"arguments": vars(a), "dataset": identity, "python": platform.python_version(),
                "torch": torch.__version__, "device": str(device), "smoke_test": a.limit is not None}
    (out / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (out / "environment.txt").write_text(environment_snapshot(), encoding="utf-8")

    train_ds, val_ds = SpaceNetDataset("train", data_dir=a.data_dir, seed=a.seed), SpaceNetDataset("val", data_dir=a.data_dir, seed=a.seed)
    if a.limit:
        train_ds, val_ds = Subset(train_ds, range(min(a.limit, len(train_ds)))), Subset(val_ds, range(min(a.limit, len(val_ds))))
    if len(train_ds) < 2:
        raise ValueError("Training requires at least two tiles for BatchNorm")
    train_dl = make_train_loader(train_ds, min(a.batch_size, len(train_ds)), a.num_workers, a.seed,
                                 pin_memory=device.type == "cuda")
    val_dl = DataLoader(val_ds, a.batch_size, shuffle=False, num_workers=a.num_workers)

    model = build_model(a.model, None if a.encoder_weights == "none" else a.encoder_weights).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"{a.model}: {n_params / 1e6:.2f}M parameters | device {device} | train {len(train_ds)} val {len(val_ds)}")

    loss_fn = CombinedLoss() if a.loss == "ce_dice" else nn.CrossEntropyLoss(ignore_index=C.IGNORE)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    cols = ["epoch", "train_loss", "val_loss", "iou_land", "iou_road", "iou_building", "miou", "pixel_acc", "lr", "epoch_time_s"]
    best, bad_epochs = -1.0, 0
    with open(log_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for epoch in range(1, a.epochs + 1):
            t0 = time.time()
            model.train()
            total, n = 0.0, 0
            for x, y in train_dl:
                x, y = x.to(device), y.to(device)
                opt.zero_grad(set_to_none=True)
                with torch.autocast(device.type, enabled=use_amp):
                    loss = loss_fn(model(x), y)
                if not torch.isfinite(loss):
                    raise RuntimeError("Non-finite training loss; inspect no-data crops")
                scaler.scale(loss).backward()
                scaler.step(opt)
                scaler.update()
                total += loss.item() * x.size(0)
                n += x.size(0)
            train_loss = total / n
            lr = opt.param_groups[0]["lr"]
            sched.step()
            val_loss, m = evaluate(model, val_dl, loss_fn, device)
            dt = time.time() - t0
            w.writerow([epoch, f"{train_loss:.4f}", f"{val_loss:.4f}", *[f"{v:.4f}" for v in m["iou"]],
                        f"{m['miou']:.4f}", f"{m['acc']:.4f}", f"{lr:.6f}", f"{dt:.1f}"])
            f.flush()
            print(f"ep {epoch:02d} train {train_loss:.4f} val {val_loss:.4f} IoU land/road/bldg "
                  f"{m['iou'][0]:.3f}/{m['iou'][1]:.3f}/{m['iou'][2]:.3f} mIoU {m['miou']:.4f} acc {m['acc']:.4f} {dt:.0f}s")
            if not all(np.isfinite(v) for v in (train_loss, val_loss, m["miou"])):
                raise RuntimeError("Training or validation metric is not finite")
            if m["miou"] > best:
                best, bad_epochs = m["miou"], 0
                torch.save({"model": a.model, "state_dict": model.state_dict(), "epoch": epoch, "val_miou": best,
                            "seed": a.seed, "experiment": a.experiment, "dataset": identity,
                            "encoder_weights": a.encoder_weights, "loss": a.loss,
                            "smoke_test": a.limit is not None}, ckpt)
            else:
                bad_epochs += 1
                if bad_epochs >= a.patience:
                    print(f"early stopping at epoch {epoch} (best mIoU {best:.4f})")
                    break
    print(f"best val mIoU {best:.4f} -> {ckpt}")


if __name__ == "__main__":
    main()
