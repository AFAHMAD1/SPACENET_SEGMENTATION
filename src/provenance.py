"""Dataset identity shared by preparation, training, evaluation and the demo."""
import hashlib
import json
from pathlib import Path

import config as C


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dataset_identity(data_dir):
    data = Path(data_dir)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("protocol") != C.PROTOCOL_VERSION:
        raise ValueError("Dataset does not implement the proposal protocol; rebuild it")
    for name in ("splits.csv", "stretch.json"):
        if sha256(data / name) != manifest["files"][name]:
            raise ValueError(f"Dataset provenance mismatch: {name}")
    return {"manifest_sha256": sha256(data / "manifest.json"),
            "splits_sha256": manifest["files"]["splits.csv"],
            "method": manifest["method"], "protocol": manifest["protocol"]}


def run_prefix(experiment, model, seed):
    """File-name stem that identifies a run even when files are copied out of their folders."""
    return f"{experiment}_{model}_seed{seed}"


def _single(folder, model, suffix):
    matches = sorted(Path(folder).glob(f"*_{model}_seed*_{suffix}"))
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected exactly one *_{model}_seed*_{suffix} in {folder}, found {len(matches)}")
    return matches[0]


def checkpoint_path(run_dir, model):
    return _single(Path(run_dir) / "models", model, "best.pth")


def log_path(run_dir, model):
    return _single(Path(run_dir) / "results", model, "log.csv")


# ---------------------------------------------------------------------------
# Image/mask checksums: stale or swapped PNGs must never be trained or evaluated.

KINDS = ("images", "masks")


def active_tile_ids(data_dir):
    import pandas as pd
    frame = pd.read_csv(Path(data_dir) / "splits.csv")
    return sorted(frame.tile_id[frame.split.isin(["train", "val", "test"])])


def checksums(data_dir, tile_ids):
    """{kind: {tile_id: [size_bytes, sha256]}} for every image and mask PNG of the given tiles."""
    data = Path(data_dir)
    out = {}
    for kind in KINDS:
        out[kind] = {}
        for tid in sorted(tile_ids):
            p = data / kind / f"{tid}.png"
            out[kind][tid] = [p.stat().st_size, sha256(p)]
    return out


def verify_files(data_dir, full=False, sample=16):
    """Check every image/mask against manifest.json; raise ValueError on any mismatch.

    Always: the recorded tile set equals the active tiles of splits.csv, and every file exists
    with its recorded size. full=False additionally hashes a fixed sample of `sample` tiles
    (both kinds); full=True hashes every file. Returns the number of files hashed.
    """
    data = Path(data_dir)
    manifest = json.loads((data / "manifest.json").read_text(encoding="utf-8"))
    recorded = manifest.get("checksums")
    if not recorded:
        raise ValueError(f"{data}: manifest.json has no image/mask checksums. Rebuild the dataset with "
                         "src/build_dataset.py, or seal verified files with src/seal_dataset.py.")
    ids = active_tile_ids(data)
    problems = []
    for kind in KINDS:
        if set(recorded.get(kind, {})) != set(ids):
            problems.append(f"{kind}: recorded tiles differ from the train/val/test tiles in splits.csv")
            continue
        for tid in ids:
            p = data / kind / f"{tid}.png"
            if not p.exists():
                problems.append(f"missing {kind}/{tid}.png")
            elif p.stat().st_size != recorded[kind][tid][0]:
                problems.append(f"size mismatch {kind}/{tid}.png")
    if not problems:
        chosen = ids if full else sorted(ids, key=lambda t: hashlib.sha256(t.encode()).hexdigest())[:sample]
        for kind in KINDS:
            for tid in chosen:
                if sha256(data / kind / f"{tid}.png") != recorded[kind][tid][1]:
                    problems.append(f"content mismatch {kind}/{tid}.png")
    if problems:
        shown = "; ".join(problems[:5]) + (f"; ... ({len(problems)} problems)" if len(problems) > 5 else "")
        raise ValueError(f"Stale or modified dataset files in {data}: {shown}. These images/masks do not "
                         "belong to this manifest (split/stretch). Rebuild with src/build_dataset.py.")
    return len(chosen) * len(KINDS)
