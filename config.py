from pathlib import Path

ROOT = Path(__file__).resolve().parent


def find_dir(parent, name):
    # Supaya data/raw dan data/Raw sama-sama ketemu (beda Windows vs Linux).
    if parent.exists():
        for child in parent.iterdir():
            if child.is_dir() and child.name.casefold() == name.casefold():
                return child
    return parent / name


DATA_DIR = find_dir(ROOT, "data")
RAW_DIR = find_dir(DATA_DIR, "raw")
PROCESSED_DIR = find_dir(DATA_DIR, "processed")
MODEL_DIR = PROCESSED_DIR / "model"
GEOJSON_PATH = ROOT / "assets" / "indonesia_provinces.geojson"

# Nama provinsi di GeoJSON yang beda dari data PIHPS.
PROVINCE_GEO_NAMES = {
    "DI Yogyakarta": "Yogyakarta",
    "DKI Jakarta": "Jakarta Raya",
    "Kepulauan Bangka Belitung": "Bangka-Belitung",
}

COL_DATE = "Date_Param"
COL_COMMODITY = "Commodity_Name"
COL_PROVINCE = "Province_Name"
COL_PRICE = "Price"

INTERP_LIMIT = 7
RANDOM_STATE = 42
K_FINAL = 4
SPIKE_LOG_THRESHOLD = 0.05

CLUSTER_FEATURES = [
    "median_mean_price",
    "cv_price_mean",
    "spike_freq_mean",
    "max_rolling_vol_30_mean",
    "range_ratio_mean",
]

EXPECTED_COMMODITIES = [
    "Beras", "Daging Ayam", "Daging Sapi", "Telur Ayam",
    "Bawang Merah", "Bawang Putih", "Cabai Merah", "Cabai Rawit",
    "Minyak Goreng", "Gula Pasir",
]
