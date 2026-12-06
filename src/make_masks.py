
import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from PIL import Image
from rasterio.features import rasterize
from shapely.geometry import box
from tqdm import tqdm

import config as C


def tile_id(path):
    return path.stem.replace("RGB-PanSharpen_", "")


def load_roads():
    """Merge features in UTM 31N and buffer by half the estimated road width."""
    frames = [gpd.read_file(f) for f in sorted(C.ROAD_DIR.glob("*.geojson"))]
    if not frames or not any(len(f) for f in frames):
        raise FileNotFoundError(f"No road annotations in {C.ROAD_DIR}")
    if any(f.crs is None for f in frames):
        raise ValueError("Road annotations must declare their CRS")
    roads = gpd.GeoDataFrame(pd.concat([f.to_crs(C.METRIC_CRS) for f in frames if len(f)], ignore_index=True),
                             crs=C.METRIC_CRS)
    lanes = pd.to_numeric(roads.get("lane_number", pd.Series(np.nan, index=roads.index)), errors="coerce")
    lanes = lanes.where(lanes > 0, C.DEFAULT_LANES).fillna(C.DEFAULT_LANES)
    width = (lanes * C.LANE_WIDTH_M).clip(C.MIN_WIDTH_M, C.MAX_WIDTH_M)
    metric = roads.to_crs(C.METRIC_CRS)
    metric["geometry"] = metric.geometry.buffer(width / 2.0)
    return metric[["geometry"]]


def _hist_percentile(hist, q):
    """numpy-style linear-interpolated percentile from an integer-value histogram."""
    cum = np.cumsum(hist)
    rank = q / 100 * (cum[-1] - 1)
    lo_v = np.searchsorted(cum, np.floor(rank) + 1)
    hi_v = np.searchsorted(cum, np.ceil(rank) + 1)
    return lo_v + (hi_v - lo_v) * (rank - np.floor(rank))


def percentile_stretch(tiles):
    """Global per-band (lo, hi) over EVERY pixel of the given (training) tiles; zero (nodata) pixels ignored.

    Exact percentiles from per-band integer histograms, so all training tiles fit in little memory.
    """
    if not tiles:
        raise ValueError("No training tiles available for fitting the stretch")
    hist = None
    for p in sorted(tiles):
        with rasterio.open(p) as r:
            a = r.read().reshape(3, -1)
        if not np.issubdtype(a.dtype, np.integer) or a.min() < 0:
            raise ValueError(f"Expected non-negative integer imagery: {p}")
        a = a[:, a.any(axis=0)]
        if hist is None:
            hist = [np.zeros(1, dtype="int64") for _ in range(3)]
        for b in range(3):
            h = np.bincount(a[b], minlength=len(hist[b]))
            if len(h) > len(hist[b]):
                hist[b] = np.pad(hist[b], (0, len(h) - len(hist[b])))
            hist[b][:len(h)] += h
    lo = np.array([_hist_percentile(h, C.STRETCH_PCT[0]) for h in hist], dtype="float64")
    hi = np.array([_hist_percentile(h, C.STRETCH_PCT[1]) for h in hist], dtype="float64")
    if not np.all(np.isfinite(lo)) or not np.all(hi > lo):
        raise ValueError("Degenerate training percentiles; inspect the raw imagery")
    return lo, hi


def to_uint8(arr, lo, hi):
    out = (arr.astype("float32") - lo[:, None, None]) / (hi - lo)[:, None, None]
    return (np.clip(out, 0, 1) * 255).round().astype("uint8").transpose(1, 2, 0)


def build_mask(shape, transform, roads, buildings, nodata=None):
    mask = np.zeros(shape, dtype="uint8")
    if len(roads):
        mask = rasterize(((g, C.ROAD) for g in roads.geometry), out_shape=shape,
                         transform=transform, fill=0, dtype="uint8")
    if len(buildings):
        b = rasterize(((g, C.BUILDING) for g in buildings.geometry), out_shape=shape,
                      transform=transform, fill=0, dtype="uint8")
        mask[b == C.BUILDING] = C.BUILDING  # buildings win on overlap
    if nodata is not None:
        mask[nodata] = C.IGNORE
    return mask


def run(keep_ids, stretch, data_dir):
    """Write selected tiles with the stretch fitted by build_dataset on train only.

    stretch=None writes masks only (labels do not depend on the stretch); build_dataset uses this
    to obtain label statistics for the stratified split before the stretch is fitted.
    """
    from pathlib import Path
    images_dir, masks_dir = Path(data_dir) / "images", Path(data_dir) / "masks"
    if stretch is not None:
        images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    tiles = sorted(C.RGB_DIR.glob("*.tif"))
    if stretch is not None:
        lo, hi = np.array(stretch["lo"]), np.array(stretch["hi"])
        print("stretch lo", lo, "hi", hi)

    roads = load_roads()
    raster_crs = None

    rows = []
    for p in tqdm(tiles):
        if tile_id(p) not in keep_ids:
            continue
        with rasterio.open(p) as r:
            bounds, transform, shape = r.bounds, r.transform, (r.height, r.width)
            if r.crs is None:
                raise ValueError(f"Missing CRS: {p}")
            if raster_crs != r.crs:
                roads = roads.to_crs(r.crs)
                raster_crs = r.crs
                sindex = roads.sindex
            tile_box = box(*bounds)
            hit = sindex.query(tile_box, predicate="intersects")
            img = r.read()
        tid = tile_id(p)
        b_path = C.BUILDING_DIR / f"buildings_{tid}.geojson"
        if not b_path.exists():
            raise FileNotFoundError(f"Missing building annotation: {b_path}")
        buildings = gpd.read_file(b_path)
        if len(buildings):
            if buildings.crs is None:
                raise ValueError(f"Missing building CRS: {b_path}")
            buildings = buildings.to_crs(raster_crs)
        nodata = ~img.any(axis=0)  # all RGB bands zero
        mask = build_mask(shape, transform, roads.iloc[hit], buildings, nodata)
        if stretch is not None:
            Image.fromarray(to_uint8(img, lo, hi)).save(images_dir / f"{tid}.png")
        Image.fromarray(mask).save(masks_dir / f"{tid}.png")
        n = mask.size
        valid = max(int((mask != C.IGNORE).sum()), 1)  # percentages exclude no-data
        rows.append({"tile_id": tid,
                     "road_pixels_%": 100 * (mask == C.ROAD).sum() / valid,
                     "building_pixels_%": 100 * (mask == C.BUILDING).sum() / valid,
                     "land_pixels_%": 100 * (mask == C.LAND).sum() / valid,
                     "nodata_pixels_%": 100 * nodata.sum() / n})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    raise SystemExit("Use python src/build_dataset.py to split before fitting the stretch")
