import numpy as np
import pandas as pd

from config import COL_COMMODITY, COL_DATE, COL_PRICE, COL_PROVINCE, INTERP_LIMIT


def _to_float(value):
    if pd.isna(value):
        return np.nan
    try:
        return float(str(value).strip().replace(",", ""))
    except ValueError:
        return np.nan


def clean_prices(df):
    df = df.copy()

    df[COL_DATE] = pd.to_datetime(df[COL_DATE], errors="coerce")
    n_bad_date = int(df[COL_DATE].isna().sum())
    df = df.dropna(subset=[COL_DATE])

    df[COL_PRICE] = df[COL_PRICE].map(_to_float)
    n_nonpositive = int((df[COL_PRICE] <= 0).sum())
    df.loc[df[COL_PRICE] <= 0, COL_PRICE] = np.nan

    n_missing = int(df[COL_PRICE].isna().sum())
    df = df.dropna(subset=[COL_PRICE])

    n_dup = int(df.duplicated([COL_DATE, COL_PROVINCE, COL_COMMODITY]).sum())
    df = (df.groupby([COL_DATE, COL_PROVINCE, COL_COMMODITY], as_index=False)[COL_PRICE]
            .mean())

    print(f"Tanggal tidak valid dibuang   : {n_bad_date:,}")
    print(f"Harga <= 0 dijadikan NaN      : {n_nonpositive:,}")
    print(f"Harga kosong dibuang          : {n_missing:,}")
    print(f"Duplikat digabung (rata-rata) : {n_dup:,}")
    print(f"Baris setelah pembersihan     : {len(df):,}")
    return df


def build_daily_panel(df):
    records, report = [], []
    grouped = df.groupby([COL_COMMODITY, COL_PROVINCE])
    total = grouped.ngroups
    print(f"Reindex & interpolasi {total} kombinasi (komoditas x provinsi)...")

    for i, ((commodity, province), group) in enumerate(grouped, 1):
        series = group.sort_values(COL_DATE).set_index(COL_DATE)[COL_PRICE]
        full_index = pd.date_range(series.index.min(), series.index.max(), freq="D")
        reindexed = series.reindex(full_index)

        n_missing = int(reindexed.isna().sum())
        filled = reindexed.interpolate(method="linear", limit=INTERP_LIMIT,
                                       limit_direction="both")
        n_left = int(filled.isna().sum())

        out = filled.reset_index()
        out.columns = [COL_DATE, COL_PRICE]
        out[COL_COMMODITY] = commodity
        out[COL_PROVINCE] = province
        records.append(out)

        report.append({
            "commodity": commodity,
            "province": province,
            "n_days_span": len(full_index),
            "n_observed": len(series),
            "n_missing_before": n_missing,
            "n_missing_after": n_left,
            "pct_filled": round((n_missing - n_left) / n_missing * 100, 2) if n_missing else 100.0,
        })

        if i % 50 == 0 or i == total:
            print(f"  {i}/{total} kombinasi selesai")

    panel = pd.concat(records, ignore_index=True)
    report_df = pd.DataFrame(report)
    print(f"Baris panel harian      : {len(panel):,}")
    print(f"Rata-rata % terisi ulang: {report_df['pct_filled'].mean():.2f}%")
    return panel, report_df
