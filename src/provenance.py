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
