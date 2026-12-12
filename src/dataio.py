import json
from pathlib import Path

import pandas as pd

from config import (
    COL_COMMODITY,
    COL_DATE,
    COL_PRICE,
    COL_PROVINCE,
    EXPECTED_COMMODITIES,
    RAW_DIR,
)


def load_raw_frames(raw_dir=RAW_DIR):
    files = sorted(raw_dir.glob("*.csv"))
    if not files:
        raise FileNotFoundError(f"Tidak ada berkas CSV di {raw_dir}")

    required = [COL_DATE, COL_COMMODITY, COL_PROVINCE, COL_PRICE]
    frames, log = [], []

    print(f"Ditemukan {len(files)} berkas CSV di {raw_dir.name}/")
    for f in files:
        tmp = pd.read_csv(f)
        missing = [c for c in required if c not in tmp.columns]
        if missing:
            print(f"  SKIP  {f.name}: kolom hilang {missing}")
            continue

        commodity = tmp[COL_COMMODITY].iloc[0]
        tmp["source_file"] = f.name
        frames.append(tmp)
        log.append({"file": f.name, "commodity": commodity, "n_rows": len(tmp)})
        print(f"  OK    {f.name:<45} {commodity:<14} ({len(tmp):>7,} baris)")

    if not frames:
        raise ValueError("Tidak ada berkas yang berhasil dimuat.")

    df = pd.concat(frames, ignore_index=True)
    print(f"Total baris gabungan: {len(df):,}")
    return df, pd.DataFrame(log)


def commodity_coverage(df):
    counts = df[COL_COMMODITY].value_counts().sort_index()
    missing = set(EXPECTED_COMMODITIES) - set(counts.index)
    extra = set(counts.index) - set(EXPECTED_COMMODITIES)

    print(f"Komoditas terdeteksi: {len(counts)}")
    for name, n in counts.items():
        print(f"  - {name:<16} ({n:>8,} baris)")
    if missing:
        print(f"  ! Belum ada: {sorted(missing)}")
    if extra:
        print(f"  i Di luar daftar standar: {sorted(extra)}")

    return counts.rename_axis("commodity").reset_index(name="n_rows")


def save_csv(df, path, **kwargs):
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, **kwargs)


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))
