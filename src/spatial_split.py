"""Geographical splitting using bounds in a common metric CRS.

Whole grid blocks are assigned to geographical bands. Tiles near another split
are removed from both sides of the boundary. Only counts determine orientation.
"""
import math
import random
from collections import Counter, defaultdict
from itertools import combinations

SPLITS = ("train", "val", "test")


def distance(a, b):
    dx = max(a["xmin"] - b["xmax"], b["xmin"] - a["xmax"], 0)
    dy = max(a["ymin"] - b["ymax"], b["ymin"] - a["ymax"], 0)
    return math.hypot(dx, dy)


def check_rows(rows):
    if len({r["tile_id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate tile identifiers")
    for r in rows:
        if not all(math.isfinite(r[k]) for k in ("xmin", "ymin", "xmax", "ymax")):
            raise ValueError("Tile bounds must be finite metric coordinates")
        if r["xmin"] >= r["xmax"] or r["ymin"] >= r["ymax"]:
            raise ValueError("Invalid tile bounds")


def verify_separation(rows, buffer_m):
    active = [r for r in rows if r["split"] in SPLITS]
    closest = None
    for a, b in combinations(active, 2):
        if a["split"] != b["split"]:
            gap = distance(a, b)
            if gap <= buffer_m:
                raise ValueError(f"Cross-split neighbours: {a['tile_id']} / {b['tile_id']}")
            closest = gap if closest is None else min(closest, gap)
    return closest


def spatial_split(rows, block_size_m=1000.0, buffer_m=30.0, seed=42):
    check_rows(rows)
    if block_size_m <= 0 or buffer_m < 0:
        raise ValueError("block_size_m must be positive and buffer_m non-negative")
    blocks = defaultdict(list)
    for row in sorted(rows, key=lambda r: r["tile_id"]):
        key = (math.floor((row["xmin"] + row["xmax"]) / (2 * block_size_m)),
               math.floor((row["ymin"] + row["ymax"]) / (2 * block_size_m)))
        blocks[key].append(dict(row, block_id=f"{key[0]}:{key[1]}"))
    if len(blocks) < 3:
        raise ValueError("Need at least three geographical blocks; reduce --block_size_m")
    candidates = []
    for axis in (0, 1):
        keys = sorted(blocks, key=lambda k: (k[axis], k[1 - axis]))
        if random.Random(seed).randrange(2):
            keys.reverse()
        cumulative = [0]
        for k in keys:
            cumulative.append(cumulative[-1] + len(blocks[k]))
        n = len(rows)
        cut1 = min(range(1, len(keys) - 1), key=lambda i: abs(cumulative[i] / n - .70))
        cut2 = min(range(cut1 + 1, len(keys)), key=lambda i: abs(cumulative[i] / n - .85))
        assigned = []
        for i, k in enumerate(keys):
            split = "train" if i < cut1 else "val" if i < cut2 else "test"
            assigned.extend(dict(r, split=split) for r in blocks[k])
        dropped = set()
        for a, b in combinations(assigned, 2):
            if a["split"] != b["split"] and distance(a, b) <= buffer_m:
                dropped.update((a["tile_id"], b["tile_id"]))
        for r in assigned:
            r["assigned_split"] = r["split"]
            if r["tile_id"] in dropped:
                r["split"] = "buffer"
        counts = Counter(r["split"] for r in assigned)
        if any(counts[s] == 0 for s in SPLITS):
            continue
        kept = sum(counts[s] for s in SPLITS)
        balance = sum(abs(counts[s] / kept - f) for s, f in zip(SPLITS, (.70, .15, .15)))
        candidates.append((balance + len(dropped) / n, axis, assigned))
    if not candidates:
        raise ValueError("Buffer emptied a split; adjust block size or inspect the footprint")
    _, axis, result = min(candidates, key=lambda c: (c[0], c[1]))
    closest = verify_separation(result, buffer_m)
    return sorted(result, key=lambda r: r["tile_id"]), {
        "axis": "xy"[axis], "block_size_m": block_size_m, "buffer_m": buffer_m,
        "minimum_cross_split_distance_m": closest,
        "counts": dict(Counter(r["split"] for r in result)), "seed": seed,
    }


def random_ablation(rows, reference, seed=42, fractions=(0.70, 0.15, 0.15)):
    """Fully random train/val/test split of the SAME tiles the block split uses.

    Tiles the block split dropped as boundary buffer are excluded, so both splits cover an
    identical tile population. The test set is the ablation's OWN random test set (it is not
    the block-split test set), and the image stretch is fitted later on this split's own
    training tiles. Geographical neighbours therefore end up in different sets by design.
    """
    check_rows(rows)
    used = {r["tile_id"] for r in reference if r["split"] in SPLITS}
    pool = sorted((r for r in rows if r["tile_id"] in used), key=lambda r: r["tile_id"])
    if len(pool) != len(used):
        raise ValueError("The reference split uses tiles that are missing from the raw population")
    random.Random(seed).shuffle(pool)
    n_train, n_val = round(fractions[0] * len(pool)), round(fractions[1] * len(pool))
    result = []
    for i, r in enumerate(pool):
        split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
        result.append(dict(r, split=split))
    result += [dict(r, split="excluded_by_block_split_buffer") for r in rows if r["tile_id"] not in used]
    return sorted(result, key=lambda r: r["tile_id"])
