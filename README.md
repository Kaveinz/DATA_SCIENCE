# Segmentasi Wilayah Berbasis Volatilitas Harga Pangan

Proyek akhir Data Science (Agroindustri). Proyek ini mengelompokkan provinsi di
Indonesia memakai **K-Means** berdasarkan karakteristik pergerakan harga sepuluh
komoditas pangan strategis (2022–2026), lalu menyajikan hasilnya lewat dashboard
Streamlit.

## Struktur proyek

```
.
├── app.py                 # Dashboard Streamlit (produk akhir)
├── main.py                # Menjalankan seluruh pipeline (persiapan + clustering)
├── config.py              # Path, parameter, dan daftar fitur terpusat
├── requirements.txt
├── assets/
│   └── indonesia_provinces.geojson   # Peta batas provinsi untuk peta tematik
├── src/
│   ├── dataio.py          # Memuat data mentah + helper baca/tulis
│   ├── cleaning.py        # Pembersihan + panel harian (reindex & interpolasi)
│   ├── features.py        # Rekayasa fitur & agregasi ke level provinsi
│   ├── eda.py             # Grafik eksplorasi data + tren lonjakan bulanan
│   ├── labeling.py        # Pelabelan klaster berbasis data
│   ├── stability.py       # Validasi stabilitas klaster (bootstrap + ARI)
│   └── clustering.py      # PCA, pemilihan k, K-Means, dan ekspor hasil
└── data/
    ├── Raw/               # Data mentah PIHPS per komoditas (CSV)
    └── processed/         # Keluaran: fitur, EDA, dan model/
```

## Cara menjalankan

```bash
pip install -r requirements.txt

# 1. Latih model dan hasilkan berkas di data/processed/model/
python main.py

# 2. Buka dashboard
streamlit run app.py
```

## Alur analisis

1. **Muat data** — gabungkan 10 berkas CSV komoditas dari `data/Raw/`.
2. **Bersihkan** — perbaiki tanggal/harga, buang nilai tak valid, gabungkan duplikat.
3. **Panel harian** — reindex tiap (komoditas, provinsi) ke kalender harian dan
   interpolasi linear maksimum 7 hari.
4. **Rekayasa fitur** — hitung *log return*, volatilitas bergulir 7/30 hari, dan
   penanda lonjakan harga (`|log return| > 5%`), lalu agregasi ke level provinsi.
5. **Normalisasi** — `RobustScaler` agar tahan terhadap outlier.
6. **Clustering** — PCA 2 komponen, evaluasi `k = 2..7`, lalu K-Means dan
   pembandingan dengan K-Medoids, Spectral, dan Agglomerative.
7. **Pelabelan** — label tiap klaster diturunkan dari profilnya (level harga,
   volatilitas, dan frekuensi lonjakan), sehingga tidak ada dua klaster yang
   mendapat label sama.
8. **Validasi stabilitas** — provinsi disampel ulang (bootstrap) 200 kali, hasil
   klaster diukur dengan Adjusted Rand Index (ARI) untuk tiap nilai k.

## Keluaran utama

- `data/processed/model/cluster_config.json` — konfigurasi & ringkasan yang dibaca dashboard.
- `data/processed/model/final_clusters.csv` — provinsi beserta klaster dan labelnya.
- `data/processed/model/metrics_by_k.csv`, `algorithm_comparison.csv`, `pca_loadings.csv`.
- `data/processed/model/stability_by_k.csv` — rata-rata ARI tiap k (validasi stabilitas).
- `data/processed/spike_trend_monthly.csv` — tren frekuensi lonjakan bulanan per komoditas.
- Grafik: `metrics_selection.png`, `pca_and_silhouette.png`, `cluster_profile_heatmap.png`,
  `stability_plot.png`, serta grafik EDA di `data/processed/`.

## Halaman dashboard

1. **Beranda** — ringkasan proyek dan segmen.
2. **Peta sebaran** — scatter level harga vs volatilitas dan peta tematik per provinsi.
3. **Analisis & rekomendasi** — profil tiap klaster, rekomendasi kebijakan, tabel lengkap.
4. **Validasi & tren** — stabilitas klaster (ARI) dan tren lonjakan harga per komoditas.

## Catatan

- Data mencakup 34 provinsi (sebelum pemekaran wilayah Papua pada 2022), sehingga
  provinsi hasil pemekaran belum termasuk.
- `k = 4` dipilih sebagai kompromi antara skor metrik (silhouette, Davies-Bouldin,
  Calinski-Harabasz) dan jumlah segmen yang masih bermakna untuk kebijakan.
