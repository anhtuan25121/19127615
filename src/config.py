"""Project settings shared by the data loader and the notebooks.

All paths are built from the location of this file, so they work from the
project root, from a notebook folder and on any machine.
"""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"

SEED = 42

# Experiment modes. QUICK is only for development and smoke tests.
# images_per_class=None means: keep every image. The time series is small,
# so both modes use the full series.
MODES = {
    "quick": {"images_per_class": 20},
    "full": {"images_per_class": None},
}

# ---------------------------------------------------------------- Part A
TS_LATITUDE = 28.6139  # Delhi
TS_LONGITUDE = 77.209
TS_START = "2015-01-01"
TS_END = "2025-12-31"
TS_TIME_STANDARD = "LST"
TS_COMMUNITY = "RE"
TS_TARGET = "T2M"
TS_SENTINEL = -999.0  # NASA POWER "no data" value
# Variable name -> unit expected from the API.
TS_UNITS = {
    "T2M": "C",
    "T2M_MAX": "C",
    "T2M_MIN": "C",
    "RH2M": "%",
    "PS": "kPa",
    "WS2M": "m/s",
    "PRECTOTCORR": "mm/day",
}
TS_VARIABLES = list(TS_UNITS)
TS_MIN_DAYS = 730  # instructor requirement: at least two years

TS_URL = (
    "https://power.larc.nasa.gov/api/temporal/daily/point"
    f"?parameters={','.join(TS_VARIABLES)}&community={TS_COMMUNITY}"
    f"&latitude={TS_LATITUDE}&longitude={TS_LONGITUDE}"
    f"&start={TS_START.replace('-', '')}&end={TS_END.replace('-', '')}"
    f"&format=JSON&time-standard={TS_TIME_STANDARD}"
)
TS_RAW_FILE = "nasa_power_delhi_2015_2025.json"

# ---------------------------------------------------------------- Part B
IMAGE_REPO = "geraldmc/plantvillage-full"
IMAGE_REVISION = "f808f2706d3ce50ce14652d2b6863d3cc30cf9c4"
IMAGE_BASE_URL = f"https://huggingface.co/datasets/{IMAGE_REPO}/resolve/{IMAGE_REVISION}/data/"
# file name -> (size in bytes, SHA-256) as published by Hugging Face (LFS).
IMAGE_FILES = {
    "train-00000-of-00002.parquet": (
        402081654, "4e0a2bd97e4b405c251663fcb36edb7b7021a4227fdaf0935d06d3c2d0ec6c98"),
    "train-00001-of-00002.parquet": (
        453035280, "bd11d930577c9fdb1def088ff87f24b39e81b688ed6dc0a2fa23ed7b1f89b078"),
}
IMAGE_HOST = "Tomato"
IMAGE_CLASSES = [
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
]
IMAGE_SOURCE_SIZE = (256, 256)
IMAGE_MIN_COUNT = 5000  # instructor requirement
RESIZE_SIZES = [32, 64, 128]  # used later by T22

# Upstream leaf maps, used only to check what 'Leaf <number>' in file names means (T21).
LEAFMAP_COMMIT = "7f7ecc7e1eaca78107e3affe7cb5abd9427e139a"
LEAFMAP_BASE_URL = (
    "https://raw.githubusercontent.com/spMohanty/PlantVillage-Dataset/"
    f"{LEAFMAP_COMMIT}/leaf_grouping/filtered_leafmaps/")
LEAFMAP_FILES = {  # file name -> (size in bytes, SHA-256) measured on 2026-12-05
    "Tomato___Bacterial_spot.csv": (
        73802, "b65be4fe76ff91caddbc384bf98874fc1f2ffc9ca85c252e35e72246dec5590e"),
    "Tomato___Late_blight.csv": (
        27190, "23b855a3eaf5b427546cda0877a6f711c6680dcf03dacc4dc398ac0cce4819c2"),
    "Tomato___healthy.csv": (
        25590, "e28d9b7f4713d8fa0140741ac8cd23d2d3016f34246a527fec8b90d97a7e410c"),
}
