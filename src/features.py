import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from config import (
    COL_COMMODITY,
    COL_DATE,
    COL_PRICE,
    COL_PROVINCE,
    SPIKE_LOG_THRESHOLD,
)

_AGG_COLS = [
    "cv_price",
    "std_log_return",
    "mean_rolling_vol_30",
    "max_rolling_vol_30",
    "spike_freq",
    "range_ratio",
]


def add_volatility_features(panel):
    panel = panel.sort_values([COL_COMMODITY, COL_PROVINCE, COL_DATE]).copy()

    panel["log_return"] = panel.groupby([COL_COMMODITY, COL_PROVINCE])[COL_PRICE].transform(
        lambda s: np.log(s).diff()
    )

    grouped = panel.groupby([COL_COMMODITY, COL_PROVINCE])
    for window in (7, 30):
        panel[f"rolling_vol_{window}"] = grouped["log_return"].transform(
            lambda s, w=window: s.rolling(w, min_periods=max(2, w // 2)).std()
        )

    panel["is_spike"] = (panel["log_return"].abs() > SPIKE_LOG_THRESHOLD).astype(int)
    print(f"Rata-rata lonjakan harian (global): {panel['is_spike'].mean():.4f}")
    return panel


def _summarize_series(group):
    price = group[COL_PRICE]
    ret = group["log_return"].dropna()
    roll = group["rolling_vol_30"].dropna()
    return pd.Series({
        "n_obs": len(price),
        "mean_price": price.mean(),
        "median_price": price.median(),
        "std_price": price.std(),
        "cv_price": price.std() / price.mean() if price.mean() > 0 else np.nan,
        "min_price": price.min(),
        "max_price": price.max(),
        "range_ratio": price.max() / price.min() if price.min() > 0 else np.nan,
        "mean_log_return": ret.mean(),
        "std_log_return": ret.std(),
        "skew_log_return": ret.skew(),
        "kurt_log_return": ret.kurt(),
        "mean_rolling_vol_30": roll.mean(),
        "max_rolling_vol_30": roll.max(),
        "spike_freq": group["is_spike"].mean(),
    })


def aggregate_per_commodity(panel):
    features = (
        panel.groupby([COL_COMMODITY, COL_PROVINCE])
        .apply(_summarize_series, include_groups=False)
        .reset_index()
    )
    print(f"Fitur per (komoditas, provinsi): {features.shape}")
    return features


def aggregate_per_province(features_pc):
    n_commodities = features_pc[COL_COMMODITY].nunique()

    if n_commodities > 1:
        province = features_pc.groupby(COL_PROVINCE)[_AGG_COLS].agg(["mean", "median"])
        province.columns = [f"{col}_{stat}" for col, stat in province.columns]
        province = province.reset_index()

        price_level = (
            features_pc.groupby(COL_PROVINCE)["mean_price"]
            .median()
            .rename("median_mean_price")
            .reset_index()
        )
        province = province.merge(price_level, on=COL_PROVINCE)

        coverage = (
            features_pc.groupby(COL_PROVINCE)[COL_COMMODITY]
            .nunique()
            .rename("n_commodities")
            .reset_index()
        )
        province = province.merge(coverage, on=COL_PROVINCE)
    else:
        province = features_pc.copy()

    print(f"Profil level provinsi: {province.shape} ({n_commodities} komoditas)")
    return province, n_commodities


def scale_features(province, feature_cols):
    scaler = RobustScaler()
    scaled = scaler.fit_transform(province[feature_cols])
    scaled_df = pd.DataFrame(scaled, columns=feature_cols)
    scaled_df.insert(0, COL_PROVINCE, province[COL_PROVINCE].values)
    print(f"Fitur ternormalisasi: {scaled_df.shape}")
    return scaled_df, scaler
