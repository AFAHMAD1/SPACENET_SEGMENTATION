from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
RGB_DIR = RAW / "AOI_3_Paris_Train" / "RGB-PanSharpen"
BUILDING_DIR = RAW / "AOI_3_Paris_Train" / "geojson" / "buildings"
ROAD_DIR = RAW / "AOI_3_Paris" / "geojson_roads_speed"
IMAGES_DIR = ROOT / "data" / "images"
MASKS_DIR = ROOT / "data" / "masks"
TILES_CSV = ROOT / "data" / "tiles.csv"
CHECK_DIR = ROOT / "results" / "mask_check"

# Classes
CLASS_NAMES = {0: "land", 1: "road", 2: "building"}
LAND, ROAD, BUILDING = 0, 1, 2
IGNORE = 255  # no-data pixels (all RGB bands 0)

# Roads
METRIC_CRS = "EPSG:32631"  # UTM 31N: road widths, blocks and separation checks
LANE_WIDTH_M = 3.5
DEFAULT_LANES = 2
MIN_WIDTH_M, MAX_WIDTH_M = 3.0, 20.0

# Image scaling
STRETCH_PCT = (2, 98)
SEED = 42
TRAIN_SEEDS = (42, 43, 44)
ABLATION_SEEDS = (42,)  # U-Net ablations: one seed each, compared with main/unet at the same seed
MAX_EPOCHS = 100
BLOCK_SIZE_M = 1000.0
SPLIT_BUFFER_M = 30.0
SPLIT_LAYOUT = "scattered"      # stratified search: whole blocks scattered at random
SPLIT_BUFFER_RULE = "one_sided"  # train loses to val/test, val loses to test
SPLIT_TRIALS = 2000              # seeded random block assignments (numpy RandomState(SEED))
MIN_TILES = 500
PROTOCOL_VERSION = "proposal-v2"  # v2: stratified block split with one-sided buffer

# Road label coverage
MIN_ROAD_COVERAGE = 98.0  # % of SN2 tile area inside the SN3 footprint union
MAX_NODATA = 50.0  # drop tiles with more than this % no-data pixels
SPLITS_CSV = ROOT / "data" / "splits.csv"
SPLIT_FRACS = {"train": 0.70, "val": 0.15, "test": 0.15}
NO_ROADS_DIR = CHECK_DIR / "no_roads"
