import pandas as pd

from config import CLUSTER_FEATURES, PROCESSED_DIR
from src import cleaning, clustering, dataio, eda, features


def run_preparation():
    print("=" * 70)
    print("TAHAP 1 - PERSIAPAN DATA")
    print("=" * 70)

    raw, load_log = dataio.load_raw_frames()
    coverage = dataio.commodity_coverage(raw)

    print("\n-- Pembersihan --")
    cleaned = cleaning.clean_prices(raw)

    print("\n-- Panel harian --")
    panel, imputation = cleaning.build_daily_panel(cleaned)
    panel = features.add_volatility_features(panel)

    print("\n-- Agregasi fitur --")
    features_pc = features.aggregate_per_commodity(panel)
    province, n_commodities = features.aggregate_per_province(features_pc)
    scaled, _ = features.scale_features(province, CLUSTER_FEATURES)

    print("\n-- Menyimpan keluaran --")
    dataio.save_csv(panel, PROCESSED_DIR / "pihps_clean_long.csv", index=False)
    dataio.save_csv(features_pc, PROCESSED_DIR / "features_prov_commodity.csv", index=False)
    dataio.save_csv(province, PROCESSED_DIR / "features_prov_aggregated.csv", index=False)
    dataio.save_csv(scaled, PROCESSED_DIR / "features_prov_scaled.csv", index=False)
    dataio.save_csv(imputation, PROCESSED_DIR / "imputation_report.csv", index=False)
    dataio.save_csv(load_log, PROCESSED_DIR / "load_log.csv", index=False)
    dataio.save_csv(coverage, PROCESSED_DIR / "commodity_coverage.csv", index=False)

    report = {
        "total_rows_raw": int(len(raw)),
        "total_rows_panel": int(len(panel)),
        "n_provinces": int(panel["Province_Name"].nunique()),
        "n_commodities": int(n_commodities),
        "date_min": str(panel["Date_Param"].min().date()),
        "date_max": str(panel["Date_Param"].max().date()),
        "avg_pct_imputed": round(float(imputation["pct_filled"].mean()), 2),
        "combos_below_90pct": int((imputation["pct_filled"] < 90).sum()),
        "avg_spike_freq": round(float(panel["is_spike"].mean()), 4),
        "avg_price": round(float(panel["Price"].mean()), 2),
    }
    dataio.write_json(report, PROCESSED_DIR / "data_quality_report.json")
    for key, value in report.items():
        print(f"  {key:<22}: {value}")

    print("\n-- Grafik EDA --")
    eda.make_eda_plots(panel, features_pc, province, PROCESSED_DIR, n_commodities)

    return province


def run_modeling(province):
    print("\n" + "=" * 70)
    print("TAHAP 2 - CLUSTERING")
    print("=" * 70)

    scaled = pd.read_csv(PROCESSED_DIR / "features_prov_scaled.csv")
    X_scaled = scaled[CLUSTER_FEATURES].values
    return clustering.run_clustering(province, X_scaled)


def main():
    province = run_preparation()
    run_modeling(province)
    print("\n" + "=" * 70)
    print("SELESAI - jalankan 'streamlit run app.py' untuk membuka dashboard")
    print("=" * 70)


if __name__ == "__main__":
    main()
