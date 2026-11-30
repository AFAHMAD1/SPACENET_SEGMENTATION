"""Package prepared datasets and source for Kaggle without raw archives."""
import argparse
import tarfile
from pathlib import Path

import config as C
from provenance import dataset_identity


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=C.ROOT / "kaggle_upload" / "spacenet_data.bin")
    a = ap.parse_args()
    for folder, method in (("data", "spatial"), ("data_random", "random")):
        if dataset_identity(C.ROOT / folder)["method"] != method:
            raise ValueError(f"Prepare {folder} before packaging")
    if a.out.exists():
        raise FileExistsError(a.out)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(a.out, "w:gz") as archive:
        for p in sorted((C.ROOT / "src").glob("*.py")):
            archive.add(p, arcname=f"src/{p.name}")
        archive.add(C.ROOT / "requirements.txt", arcname="requirements.txt")
        for folder in ("data", "data_random"):
            for p in sorted((C.ROOT / folder).glob("*")):
                if p.is_file() and p.suffix in (".json", ".csv"):
                    archive.add(p, arcname=f"{folder}/{p.name}")
            for kind in ("images", "masks"):
                for p in sorted((C.ROOT / folder / kind).glob("*.png")):
                    archive.add(p, arcname=f"{folder}/{kind}/{p.name}")
    print(a.out)


if __name__ == "__main__":
    main()
