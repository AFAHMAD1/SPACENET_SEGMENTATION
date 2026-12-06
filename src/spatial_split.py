"""Geographical splitting using bounds in a common metric CRS.

Whole grid blocks are assigned to geographical bands. Tiles near another split
are removed from both sides of the boundary. Only counts determine orientation.
"""
import math
import random
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np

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


CLASS_NAMES = ("land", "road", "building")


def _block_key(row, block_size_m):
    return (math.floor((row["xmin"] + row["xmax"]) / (2 * block_size_m)),
            math.floor((row["ymin"] + row["ymax"]) / (2 * block_size_m)))


def label_score(split_of_tile, class_counts, target=(0.70, 0.15, 0.15)):
    """Label-statistics score (lower is better); split_of_tile: 0/1/2 = train/val/test, -1 = buffer.

    Both terms are in percentage points: sum_s |100*n_s/N - 100*target_s| plus
    sum_s sum_c |class %_(s,c) - overall class %_c|, overall = all active tiles of this assignment.
    Uses label pixel counts only, never model output.
    """
    active = split_of_tile >= 0
    n = active.sum()
    overall = class_counts[active].sum(0)
    overall_pct = 100 * overall / overall.sum()
    size_term, class_term, per_split = 0.0, 0.0, []
    for k, frac in enumerate(target):
        members = split_of_tile == k
        c = class_counts[members].sum(0)
        pct = 100 * c / c.sum()
        size_term += abs(100 * members.sum() / n - 100 * frac)
        class_term += float(np.abs(pct - overall_pct).sum())
        per_split.append(pct)
    return size_term + class_term, size_term, class_term, per_split


def apply_buffer(assigned, close, rule="two_sided"):
    """Remove tiles of different splits that lie within the buffer (close = index pairs within buffer_m).

    two_sided: remove both tiles of every such pair (the original rule).
    one_sided: remove only one tile per pair - train loses to val/test, val loses to test - repeated
               until no val/test tile touches train and no test tile touches val.
    Split codes: 0 train, 1 val, 2 test, -1 removed (buffer).
    """
    split = np.array(assigned, copy=True)
    if rule == "two_sided":
        crossing = split[close[:, 0]] != split[close[:, 1]]
        split[close[crossing].ravel()] = -1
        return split
    if rule != "one_sided":
        raise ValueError(f"Unknown buffer rule: {rule}")
    while True:
        a, b = split[close[:, 0]], split[close[:, 1]]
        live = (a >= 0) & (b >= 0) & (a != b)
        if not live.any():
            return split
        # the lower code loses: train (0) < val (1) < test (2)
        split[np.where(a[live] < b[live], close[live, 0], close[live, 1])] = -1


def _scattered(rng, block_size, n, target):
    order = rng.permutation(len(block_size))
    before = np.concatenate([[0], np.cumsum(block_size[order])[:-1]]) / n
    split_of_block = np.empty(len(block_size), dtype=int)
    split_of_block[order] = np.where(before < target[0], 0, np.where(before < target[0] + target[1], 1, 2))
    return split_of_block


def _compact(rng, block_size, n, target, neighbours):
    """val then test: each made of 2-3 connected groups grown block by block from a random start block."""
    split_of_block = np.zeros(len(block_size), dtype=int)  # everything not grown is train
    free = np.ones(len(block_size), dtype=bool)
    for code in (1, 2):
        quota = target[code] * n
        groups = rng.randint(2, 4)  # 2 or 3
        taken = 0
        for g in range(groups):
            group_quota = quota * (g + 1) / groups  # cumulative tiles this split should have after group g
            candidates = np.flatnonzero(free)
            if not len(candidates) or taken >= group_quota:
                continue
            start = candidates[rng.randint(len(candidates))]
            members, frontier = [start], set()
            free[start] = False
            split_of_block[start] = code
            taken += block_size[start]
            frontier.update(j for j in neighbours[start] if free[j])
            while taken < group_quota and frontier:
                nxt = sorted(frontier)[rng.randint(len(frontier))]
                frontier.discard(nxt)
                free[nxt] = False
                split_of_block[nxt] = code
                taken += block_size[nxt]
                frontier.update(j for j in neighbours[nxt] if free[j])
    return split_of_block


def stratified_split(rows, class_counts, block_size_m, buffer_m=30.0, seed=42, n_trials=2000,
                     min_tiles=500, target=(0.70, 0.15, 0.15), layout="scattered", buffer_rule="two_sided"):
    """Search random whole-block assignments and keep the one with the most balanced labels.

    rows: dicts with tile_id and metric bounds. class_counts: {tile_id: (land, road, building) pixel counts}.
    layout "scattered": each trial shuffles the blocks (numpy RandomState(seed)) and fills train, then
    val, then test up to 70% / 85% of tiles. layout "compact": val and test are each 2-3 connected groups
    of neighbouring blocks (8-neighbourhood) grown from random start blocks; train is the rest.
    The buffer rule (apply_buffer) then removes tiles within buffer_m of another split. Trials with
    < min_tiles tiles, an empty split or any remaining cross-split pair within buffer_m are discarded;
    the rest are ranked by label_score (label statistics only).
    """
    check_rows(rows)
    if layout not in ("scattered", "compact"):
        raise ValueError(f"Unknown layout: {layout}")
    rows = sorted(rows, key=lambda r: r["tile_id"])
    counts = np.array([class_counts[r["tile_id"]] for r in rows], dtype="float64")
    keys = [_block_key(r, block_size_m) for r in rows]
    block_ids = sorted(set(keys))
    if len(block_ids) < 3:
        raise ValueError("Need at least three geographical blocks; reduce block_size_m")
    index = {k: i for i, k in enumerate(block_ids)}
    block_of_tile = np.array([index[k] for k in keys])
    block_size = np.bincount(block_of_tile, minlength=len(block_ids))
    neighbours = [[index[(x + dx, y + dy)] for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                   if (dx or dy) and (x + dx, y + dy) in index] for x, y in block_ids]
    close = np.array([(i, j) for i, j in combinations(range(len(rows)), 2)
                      if distance(rows[i], rows[j]) <= buffer_m], dtype=int).reshape(-1, 2)
    rng = np.random.RandomState(seed)
    n, best, valid = len(rows), None, 0
    for trial in range(n_trials):
        if layout == "scattered":
            split_of_block = _scattered(rng, block_size, n, target)
        else:
            split_of_block = _compact(rng, block_size, n, target, neighbours)
        assigned = split_of_block[block_of_tile]
        split = apply_buffer(assigned, close, buffer_rule)
        if (split >= 0).sum() < min_tiles or any((split == k).sum() == 0 for k in range(3)):
            continue
        a, b = split[close[:, 0]], split[close[:, 1]]
        # adjacency assert: no val/test tile touches train, no test tile touches val
        if ((a >= 0) & (b >= 0) & (a != b)).any():
            continue
        valid += 1
        score = label_score(split, counts, target)
        if best is None or score[0] < best[0][0]:
            best = (score, trial, assigned, split)
    if best is None:
        raise ValueError(f"No valid assignment among {n_trials} trials at {block_size_m:g} m "
                         f"({layout}, {buffer_rule})")
    (score, size_term, class_term, per_split), trial, assigned, split = best
    names = {**dict(enumerate(SPLITS)), -1: "buffer"}
    result = [dict(r, block_id=f"{keys[i][0]}:{keys[i][1]}", assigned_split=SPLITS[assigned[i]],
                   split=names[int(split[i])]) for i, r in enumerate(rows)]
    closest = verify_separation(result, buffer_m)
    return result, {
        "mode": "stratified", "layout": layout, "buffer_rule": buffer_rule,
        "block_size_m": block_size_m, "buffer_m": buffer_m, "seed": seed,
        "n_trials": n_trials, "valid_trials": valid, "best_trial": trial,
        "score": score, "size_term": size_term, "class_term": class_term,
        "minimum_cross_split_distance_m": closest,
        "counts": dict(Counter(r["split"] for r in result)),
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
