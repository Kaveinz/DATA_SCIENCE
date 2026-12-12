import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_samples,
    silhouette_score,
)

from config import CLUSTER_FEATURES, COL_PROVINCE, K_FINAL, MODEL_DIR, RANDOM_STATE
from src import labeling, stability
from src.dataio import save_csv, write_json


def run_pca(X_scaled, features):
    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X_scaled)
    loadings = pd.DataFrame(pca.components_.T, index=features, columns=["PC1", "PC2"])
    evr = pca.explained_variance_ratio_
    print(f"PCA -> PC1 {evr[0] * 100:.2f}% | PC2 {evr[1] * 100:.2f}% | total {evr.sum() * 100:.2f}%")
    return X_pca, loadings, evr


def evaluate_k(X_pca, k_range=range(2, 8)):
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE)
        labels = km.fit_predict(X_pca)
        rows.append({
            "k": k,
            "inertia": km.inertia_,
            "silhouette": silhouette_score(X_pca, labels),
            "davies_bouldin": davies_bouldin_score(X_pca, labels),
            "calinski_harabasz": calinski_harabasz_score(X_pca, labels),
        })
    metrics = pd.DataFrame(rows)
    print(metrics.round(4).to_string(index=False))
    return metrics


def plot_k_selection(metrics, k_final, out_path):
    panels = [
        ("inertia", "Inertia (elbow)", "steelblue"),
        ("silhouette", "Silhouette (makin tinggi makin baik)", "green"),
        ("davies_bouldin", "Davies-Bouldin (makin rendah makin baik)", "orange"),
        ("calinski_harabasz", "Calinski-Harabasz (makin tinggi makin baik)", "purple"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    for ax, (column, title, color) in zip(axes.ravel(), panels):
        ax.plot(metrics["k"], metrics[column], "o-", color=color)
        ax.axvline(k_final, ls="--", color="red", alpha=0.6, label=f"k={k_final}")
        ax.set_xlabel("k")
        ax.set_title(title)
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def fit_final(X_pca, k=K_FINAL):
    km = KMeans(n_clusters=k, n_init=100, random_state=RANDOM_STATE)
    return km.fit_predict(X_pca)


def compare_algorithms(X_pca, labels_final, k=K_FINAL):
    results = {}

    def record(name, labels):
        results[name] = {
            "silhouette": silhouette_score(X_pca, labels),
            "davies_bouldin": davies_bouldin_score(X_pca, labels),
            "calinski_harabasz": calinski_harabasz_score(X_pca, labels),
        }

    record("K-Means", labels_final)

    try:
        from sklearn_extra.cluster import KMedoids

        kmedoids = KMedoids(n_clusters=k, metric="euclidean", init="k-medoids++",
                            random_state=RANDOM_STATE, max_iter=300)
        record("K-Medoids", kmedoids.fit_predict(X_pca))
    except ImportError:
        print("Lewati K-Medoids (pasang scikit-learn-extra bila ingin membandingkan)")

    record("Spectral", SpectralClustering(
        n_clusters=k, random_state=RANDOM_STATE, affinity="nearest_neighbors",
        n_neighbors=7, assign_labels="kmeans").fit_predict(X_pca))
    record("Agglomerative", AgglomerativeClustering(
        n_clusters=k, linkage="ward").fit_predict(X_pca))

    comparison = pd.DataFrame(results).T.round(4).sort_values("silhouette", ascending=False)
    print(comparison.to_string())
    return comparison


def build_profile(province, labels):
    prof = province.copy()
    prof["cluster"] = labels
    profile = prof.groupby("cluster")[CLUSTER_FEATURES].mean()
    return prof, profile


def plot_pca_and_silhouette(X_pca, labels, provinces, explained, k, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))
    palette = sns.color_palette("Set2", k)

    for cluster_id in range(k):
        mask = labels == cluster_id
        axes[0].scatter(X_pca[mask, 0], X_pca[mask, 1], s=180, c=[palette[cluster_id]],
                        edgecolor="k", alpha=0.85, label=f"Klaster {cluster_id}")
    for i, name in enumerate(provinces):
        axes[0].annotate(name[:10], (X_pca[i, 0], X_pca[i, 1]), fontsize=7, alpha=0.85,
                         xytext=(4, 4), textcoords="offset points")
    axes[0].set_xlabel(f"PC1 ({explained[0] * 100:.1f}%)")
    axes[0].set_ylabel(f"PC2 ({explained[1] * 100:.1f}%)")
    axes[0].set_title(f"Klaster K-Means (k={k}) di ruang PCA")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    sil_values = silhouette_samples(X_pca, labels)
    y_lower = 10
    sil_palette = sns.color_palette("Spectral", k)
    for cluster_id in range(k):
        cluster_sil = np.sort(sil_values[labels == cluster_id])
        y_upper = y_lower + len(cluster_sil)
        axes[1].fill_betweenx(np.arange(y_lower, y_upper), 0, cluster_sil,
                              facecolor=sil_palette[cluster_id], edgecolor="k", alpha=0.8)
        axes[1].text(-0.05, y_lower + 0.5 * len(cluster_sil), str(cluster_id))
        y_lower = y_upper + 10
    mean_sil = silhouette_score(X_pca, labels)
    axes[1].axvline(mean_sil, ls="--", color="red", label=f"Rata-rata = {mean_sil:.3f}")
    axes[1].set_xlabel("Koefisien silhouette")
    axes[1].set_ylabel("Label klaster")
    axes[1].set_title("Silhouette plot")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def plot_cluster_heatmap(X_scaled, features, labels, k, out_path):
    heat = pd.DataFrame(X_scaled, columns=features)
    heat["cluster"] = labels
    cluster_mean = heat.groupby("cluster")[features].mean()

    plt.figure(figsize=(10, k * 1.2 + 2))
    sns.heatmap(cluster_mean.T, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
                cbar_kws={"label": "Nilai ternormalisasi"})
    plt.title(f"Profil klaster (fitur ternormalisasi, k={k})")
    plt.xlabel("Klaster")
    plt.ylabel("Fitur")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()


def run_clustering(province, X_scaled):
    output_dir = MODEL_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    features = CLUSTER_FEATURES
    provinces = province[COL_PROVINCE].values

    print("\n[Modeling] PCA")
    X_pca, loadings, evr = run_pca(X_scaled, features)
    save_csv(loadings.round(3).rename_axis("feature"), output_dir / "pca_loadings.csv")

    print("\n[Modeling] Evaluasi jumlah klaster")
    metrics = evaluate_k(X_pca)
    save_csv(metrics, output_dir / "metrics_by_k.csv", index=False)
    plot_k_selection(metrics, K_FINAL, output_dir / "metrics_selection.png")
    print(f"k final = {K_FINAL}")

    print("\n[Modeling] K-Means final")
    labels_final = fit_final(X_pca, K_FINAL)
    final_scores = {
        "silhouette": float(silhouette_score(X_pca, labels_final)),
        "davies_bouldin": float(davies_bouldin_score(X_pca, labels_final)),
        "calinski_harabasz": float(calinski_harabasz_score(X_pca, labels_final)),
    }
    print(f"Silhouette {final_scores['silhouette']:.4f} | "
          f"Davies-Bouldin {final_scores['davies_bouldin']:.4f} | "
          f"Calinski-Harabasz {final_scores['calinski_harabasz']:.4f}")

    print("\n[Modeling] Validasi stabilitas klaster (bootstrap + ARI)")
    stability_summary, scores_by_k = stability.stability_by_k(X_pca)
    save_csv(stability_summary.round(4), output_dir / "stability_by_k.csv", index=False)
    stability.plot_stability(scores_by_k, K_FINAL, output_dir / "stability_plot.png")
    mean_ari_final = float(
        stability_summary.loc[stability_summary["k"] == K_FINAL, "mean_ari"].iloc[0]
    )
    print(f"Rata-rata ARI (k={K_FINAL}): {mean_ari_final:.4f} "
          f"-> {stability.describe_stability(mean_ari_final)}")

    print("\n[Modeling] Perbandingan algoritma klaster")
    comparison = compare_algorithms(X_pca, labels_final)
    save_csv(comparison.rename_axis("algorithm"), output_dir / "algorithm_comparison.csv")

    print("\n[Modeling] Profil klaster")
    prof, profile = build_profile(province, labels_final)
    descriptions = labeling.describe_clusters(profile, province)
    prof["cluster_label"] = prof["cluster"].map(lambda c: descriptions[int(c)]["label"])
    prof["cluster_narrative"] = prof["cluster"].map(
        lambda c: descriptions[int(c)]["narrative"])
    save_csv(prof, output_dir / "final_clusters.csv", index=False)

    summary = (
        prof.groupby(["cluster", "cluster_label", "cluster_narrative"])
        .agg(
            n_provinces=(COL_PROVINCE, "count"),
            provinces=(COL_PROVINCE, lambda x: ", ".join(sorted(x))),
            median_price=("median_mean_price", "median"),
            mean_cv=("cv_price_mean", "mean"),
            mean_spike=("spike_freq_mean", "mean"),
        )
        .reset_index()
    )
    save_csv(summary, output_dir / "cluster_summary.csv", index=False)

    for cluster_id in sorted(prof["cluster"].unique()):
        members = sorted(prof.loc[prof["cluster"] == cluster_id, COL_PROVINCE])
        print(f"  Klaster {cluster_id} ({len(members):>2}): "
              f"{descriptions[int(cluster_id)]['narrative']}")
        print(f"    {', '.join(members)}")

    print("\n[Modeling] Visualisasi")
    plot_pca_and_silhouette(X_pca, labels_final, provinces, evr, K_FINAL,
                            output_dir / "pca_and_silhouette.png")
    plot_cluster_heatmap(X_scaled, features, labels_final, K_FINAL,
                         output_dir / "cluster_profile_heatmap.png")

    config = build_config(prof, profile, descriptions, final_scores, evr,
                          stability_summary, mean_ari_final)
    write_json(config, output_dir / "cluster_config.json")
    return config


def build_config(prof, profile, descriptions, final_scores, evr,
                 stability_summary, mean_ari_final):
    clusters = {}
    for cluster_id in sorted(prof["cluster"].unique()):
        cluster_id = int(cluster_id)
        members = sorted(prof.loc[prof["cluster"] == cluster_id, COL_PROVINCE].tolist())
        row = profile.loc[cluster_id]
        info = descriptions[cluster_id]
        clusters[str(cluster_id)] = {
            "label": info["label"],
            "narrative": info["narrative"],
            "recommendation": info["recommendation"],
            "price_level": info["price_level"],
            "volatility_level": info["volatility_level"],
            "spike_level": info["spike_level"],
            "n_provinces": len(members),
            "provinces": members,
            "median_price": float(row["median_mean_price"]),
            "cv": float(row["cv_price_mean"]),
            "spike_freq": float(row["spike_freq_mean"]),
        }

    return {
        "k": K_FINAL,
        "random_state": RANDOM_STATE,
        "features": CLUSTER_FEATURES,
        "n_provinces": int(prof[COL_PROVINCE].nunique()),
        "n_commodities": int(prof["n_commodities"].max()),
        "explained_variance": [float(evr[0]), float(evr[1])],
        "metrics": final_scores,
        "stability": {
            "n_bootstrap": int(stability_summary["n_runs"].max()),
            "k_final_mean_ari": mean_ari_final,
            "interpretation": stability.describe_stability(mean_ari_final),
            "by_k": stability_summary.round(4).to_dict("records"),
        },
        "clusters": clusters,
    }
