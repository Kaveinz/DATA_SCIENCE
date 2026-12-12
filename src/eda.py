import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from config import COL_COMMODITY, COL_DATE, COL_PRICE, COL_PROVINCE


def _finish(path):
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()


def make_eda_plots(panel, features_pc, province, out_dir, n_commodities):
    sns.set_style("whitegrid")

    if n_commodities > 1:
        plt.figure(figsize=(12, 5))
        sns.boxplot(data=panel, x=COL_COMMODITY, y=COL_PRICE)
        plt.xticks(rotation=45, ha="right")
        plt.title("Distribusi harga harian per komoditas (2022-2026)")
        _finish(out_dir / "eda_price_by_commodity.png")

    plt.figure(figsize=(12, 5))
    sns.boxplot(data=panel.dropna(subset=["rolling_vol_30"]),
                x=COL_COMMODITY, y="rolling_vol_30")
    plt.xticks(rotation=45, ha="right")
    plt.title("Volatilitas bergulir 30 hari per komoditas")
    _finish(out_dir / "eda_volatility_by_commodity.png")

    pivot = features_pc.pivot(index=COL_PROVINCE, columns=COL_COMMODITY, values="spike_freq")
    plt.figure(figsize=(10, 12))
    sns.heatmap(pivot, cmap="Reds", cbar_kws={"label": "Frekuensi lonjakan"})
    plt.title("Frekuensi lonjakan harga (>5%) per provinsi x komoditas")
    _finish(out_dir / "eda_spike_heatmap.png")

    price_col = "median_mean_price" if n_commodities > 1 else "mean_price"
    vol_col = "cv_price_mean" if n_commodities > 1 else "cv_price"
    plt.figure(figsize=(10, 7))
    plt.scatter(province[price_col], province[vol_col], alpha=0.7, c="steelblue",
                edgecolor="k", s=60)
    for _, row in province.iterrows():
        plt.annotate(row[COL_PROVINCE][:10], (row[price_col], row[vol_col]),
                     fontsize=7, alpha=0.85)
    plt.xlabel("Level harga (median lintas komoditas)")
    plt.ylabel("Volatilitas relatif (CV)")
    plt.title("Peta sebar provinsi: level harga vs volatilitas")
    _finish(out_dir / "eda_price_vs_volatility.png")

    plt.figure(figsize=(10, 5))
    (panel.groupby(COL_COMMODITY)["is_spike"].mean().sort_values()
          .plot(kind="barh", color="coral"))
    plt.xlabel("Rata-rata frekuensi lonjakan (>5%)")
    plt.title("Tingkat volatilitas relatif antar komoditas")
    _finish(out_dir / "eda_spike_by_commodity.png")

    print(f"5 grafik EDA tersimpan di {out_dir}/")

    trend = (
        panel.assign(month=panel[COL_DATE].dt.to_period("M").dt.to_timestamp())
        .groupby(["month", COL_COMMODITY])["is_spike"]
        .mean()
        .reset_index()
    )
    trend.to_csv(out_dir / "spike_trend_monthly.csv", index=False)
    print(f"Tren lonjakan bulanan tersimpan: {trend.shape}")
