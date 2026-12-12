import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

from config import RANDOM_STATE


def bootstrap_ari(X, reference_labels, k, n_boot=200, seed=RANDOM_STATE):
    # Ambil sampel provinsi dengan pengembalian, klaster ulang, lalu bandingkan
    # hasilnya dengan klaster acuan memakai Adjusted Rand Index.
    rng = np.random.default_rng(seed)
    n_samples = X.shape[0]
    scores = []

    for _ in range(n_boot):
        idx = rng.integers(0, n_samples, n_samples)
        ref = reference_labels[idx]
        if len(np.unique(ref)) < 2:
            continue

        model = KMeans(n_clusters=k, n_init=10, random_state=int(rng.integers(0, 1_000_000)))
        labels = model.fit_predict(X[idx])
        if len(np.unique(labels)) < 2:
            continue

        scores.append(adjusted_rand_score(ref, labels))

    return np.array(scores)


def stability_by_k(X, k_values=range(2, 8), n_boot=200, seed=RANDOM_STATE):
    summary_rows, scores_by_k = [], {}

    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit_predict(X)
        scores = bootstrap_ari(X, labels, k, n_boot=n_boot, seed=seed + k)
        scores_by_k[k] = scores
        summary_rows.append({
            "k": k,
            "mean_ari": scores.mean(),
            "std_ari": scores.std(),
            "min_ari": scores.min(),
            "n_runs": len(scores),
        })

    return pd.DataFrame(summary_rows), scores_by_k


def describe_stability(mean_ari):
    if mean_ari >= 0.80:
        return "sangat stabil"
    if mean_ari >= 0.65:
        return "cukup stabil"
    if mean_ari >= 0.50:
        return "cukup bergejolak"
    return "tidak stabil"


def plot_stability(scores_by_k, k_final, out_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ks = list(scores_by_k)
    axes[0].boxplot([scores_by_k[k] for k in ks], tick_labels=[str(k) for k in ks])
    axes[0].axhline(0.75, ls="--", color="red", alpha=0.6, label="Ambang stabil (0.75)")
    axes[0].set_xlabel("Jumlah klaster (k)")
    axes[0].set_ylabel("Adjusted Rand Index")
    axes[0].set_title("Stabilitas klaster per nilai k")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    final_scores = scores_by_k[k_final]
    axes[1].hist(final_scores, bins=20, color="steelblue", edgecolor="k", alpha=0.85)
    axes[1].axvline(final_scores.mean(), ls="--", color="red",
                    label=f"Rata-rata = {final_scores.mean():.3f}")
    axes[1].set_xlabel("Adjusted Rand Index")
    axes[1].set_ylabel("Frekuensi")
    axes[1].set_title(f"Sebaran ARI bootstrap (k={k_final})")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
