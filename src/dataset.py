import random
from pathlib import Path

import albumentations as A
import numpy as np
import pandas as pd
import torch
from albumentations.pytorch import ToTensorV2
from PIL import Image
from torch.utils.data import Dataset, get_worker_info

import config as C
from provenance import verify_files

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CROP = 512


def get_transforms(train):
    # No fixed Compose seed: a seed baked into the pipeline is copied into every DataLoader
    # worker (and re-copied every epoch), so all workers would draw identical random numbers.
    # Randomness is seeded explicitly instead: SpaceNetDataset.reseed() and worker_init_fn().
    if train:
        spatial = [A.RandomCrop(CROP, CROP),
                   A.HorizontalFlip(p=0.5),
                   A.VerticalFlip(p=0.5),
                   A.RandomRotate90(p=1.0),
                   # light photometric jitter; touches the image only, never the mask
                   A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5)]
    else:
        spatial = [A.CenterCrop(CROP, CROP)]
    return A.Compose(spatial + [A.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD), ToTensorV2()])


class SpaceNetDataset(Dataset):
    """Image/mask pairs for one split. Mask values: 0 land, 1 road, 2 building, 255 ignore."""

    def __init__(self, split, transform=None, data_dir=None, seed=C.SEED):
        self.data_dir = Path(data_dir) if data_dir else C.ROOT / "data"  # holds images/, masks/, splits.csv
        # Refuse stale images/masks: sizes of all files + hashes of a fixed sample must match manifest.json.
        verify_files(self.data_dir)
        df = pd.read_csv(self.data_dir / "splits.csv")
        if df.tile_id.duplicated().any() or not set(df.split).issubset({"train", "val", "test", "buffer"}):
            raise ValueError("Invalid or duplicate split assignments")
        self.ids = sorted(df.tile_id[df.split == split])
        if not self.ids:
            raise ValueError(f"Empty split: {split}")
        self.transform = transform if transform is not None else get_transforms(split == "train")
        self.reseed(seed)

    def reseed(self, seed):
        """Reset the augmentation random state (used for num_workers=0 and by worker_init_fn)."""
        if hasattr(self.transform, "set_random_seed"):
            self.transform.set_random_seed(int(seed) % 2 ** 32)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        tid = self.ids[i]
        image = np.array(Image.open(self.data_dir / "images" / f"{tid}.png").convert("RGB"))
        mask = np.array(Image.open(self.data_dir / "masks" / f"{tid}.png"))
        out = self.transform(image=image, mask=mask)
        return out["image"].float(), out["mask"].long()  # (3,512,512) float, (512,512) long


def worker_init_fn(worker_id):
    """Different, reproducible augmentation randomness for every worker and every epoch.

    torch.initial_seed() inside a worker is base_seed + worker_id. base_seed is drawn from the
    DataLoader's generator each time an epoch's iterator is created, so seeding that generator
    makes the whole run reproducible while workers and epochs still differ from one another.
    """
    dataset = get_worker_info().dataset
    while hasattr(dataset, "dataset"):  # unwrap torch.utils.data.Subset
        dataset = dataset.dataset
    seed = torch.initial_seed() % 2 ** 32
    if hasattr(dataset, "reseed"):
        dataset.reseed(seed)
    random.seed(seed)
    np.random.seed(seed)
