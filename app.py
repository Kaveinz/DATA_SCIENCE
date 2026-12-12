import pandas as pd
import plotly.express as px
import streamlit as st

from config import GEOJSON_PATH, MODEL_DIR, PROCESSED_DIR, PROVINCE_GEO_NAMES
from src.dataio import read_json

st.set_page_config(
    page_title="Segmentasi harga pangan",
    page_icon="🌾",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data
def load_results():
    config_path = MODEL_DIR / "cluster_config.json"
    data_path = MODEL_DIR / "final_clusters.csv"
    if not config_path.exists() or not data_path.exists():
        return None, None
    return read_json(config_path), pd.read_csv(data_path)


@st.cache_data
def load_geojson():
    return read_json(GEOJSON_PATH)


@st.cache_data
def load_spike_trend():
    path = PROCESSED_DIR / "spike_trend_monthly.csv"
    return pd.read_csv(path) if path.exists() else None


config, province = load_results()

if config is None:
    st.title("Segmentasi wilayah berbasis volatilitas harga pangan")
    st.error("Hasil model belum tersedia.", icon=":material/database_off:")
    st.info("Jalankan `python main.py` lebih dulu untuk melatih model dan membuat "
            "berkas hasil clustering di `data/processed/model/`.")
    st.stop()

clusters = config["clusters"]
province["Narasi"] = province["cluster"].astype(str).map(lambda c: clusters[c]["narrative"])
province["Deskripsi"] = province["cluster"].astype(str).map(lambda c: clusters[c]["label"])
province["geo"] = province["Province_Name"].map(lambda p: PROVINCE_GEO_NAMES.get(p, p))
cluster_order = sorted(clusters, key=int)


with st.sidebar:
    st.markdown("### Navigasi")
    page = st.segmented_control(
        "Halaman",
        ["Beranda", "Peta sebaran", "Analisis & rekomendasi", "Validasi & tren"],
        default="Beranda",
        label_visibility="collapsed",
    )
    page = page or "Beranda"

    st.divider()
    st.caption(f"{config['n_provinces']} provinsi · {config['n_commodities']} komoditas")
    st.caption(f"{len(config['features'])} fitur clustering · k = {config['k']}")
    st.caption(f"Silhouette score: {config['metrics']['silhouette']:.3f} (skala 1.0)")


if page == "Beranda":
    st.title("Segmentasi wilayah berbasis volatilitas harga pangan")
    st.markdown(
        "Dashboard ini merangkum hasil *clustering* K-Means terhadap provinsi di "
        "Indonesia berdasarkan karakteristik pergerakan harga sepuluh komoditas "
        "pangan strategis (2022–2026). Tujuannya memetakan wilayah agar kebijakan "
        "stabilisasi harga bisa lebih **tepat sasaran**, bukan seragam untuk semua "
        "daerah."
    )

    with st.container(horizontal=True):
        st.metric("Provinsi", config["n_provinces"], border=True)
        st.metric("Komoditas", config["n_commodities"], border=True)
        st.metric("Jumlah klaster", config["k"], border=True)
        st.metric("Silhouette", f"{config['metrics']['silhouette']:.3f}", border=True)

    st.subheader("Ringkasan segmen")
    for cluster_id in cluster_order:
        info = clusters[cluster_id]
        st.markdown(
            f"**Klaster {cluster_id} — {info['narrative']}** "
            f"({info['n_provinces']} provinsi)  \n"
            f"Profil: {info['label']}"
        )


elif page == "Peta sebaran":
    st.title("Peta sebaran provinsi")

    st.subheader("Level harga vs volatilitas")
    st.markdown(
        "Setiap titik mewakili satu provinsi. Sumbu datar menunjukkan volatilitas "
        "relatif (koefisien variasi), sumbu tegak menunjukkan level harga, dan "
        "ukuran titik menunjukkan seberapa sering harga melonjak."
    )

    fig = px.scatter(
        province.sort_values("Narasi"),
        x="cv_price_mean",
        y="median_mean_price",
        color="Narasi",
        hover_name="Province_Name",
        hover_data={
            "cv_price_mean": ":.3f",
            "median_mean_price": ":,.0f",
            "spike_freq_mean": ":.3f",
            "Narasi": False,
        },
        labels={
            "cv_price_mean": "Volatilitas relatif (CV)",
            "median_mean_price": "Level harga (Rp)",
            "spike_freq_mean": "Frekuensi lonjakan",
        },
        color_discrete_sequence=px.colors.qualitative.Set2,
        size="spike_freq_mean",
        size_max=26,
    )
    fig.update_layout(template="plotly_white", height=620,
                      legend_title_text="Segmen wilayah", font=dict(size=12))
    st.plotly_chart(
        fig,
        alt="Sebaran provinsi menurut level harga dan volatilitas, terbagi menjadi empat segmen",
    )

    st.subheader("Peta tematik")
    st.markdown(
        "Warna tiap provinsi menunjukkan segmen klasternya. Peta ini memudahkan "
        "melihat pola spasial — misalnya apakah wilayah dengan harga tinggi "
        "cenderung mengelompok di satu kawasan."
    )
    choropleth = px.choropleth(
        province,
        geojson=load_geojson(),
        locations="geo",
        featureidkey="properties.state",
        color="Narasi",
        hover_name="Province_Name",
        hover_data={
            "median_mean_price": ":,.0f",
            "cv_price_mean": ":.3f",
            "Narasi": False,
            "geo": False,
        },
        color_discrete_sequence=px.colors.qualitative.Set2,
    )
    choropleth.update_geos(fitbounds="locations", visible=False)
    choropleth.update_layout(height=560, margin=dict(l=0, r=0, t=0, b=0),
                             legend_title_text="Segmen wilayah")
    st.plotly_chart(
        choropleth,
        alt="Peta tematik provinsi Indonesia menurut segmen klaster harga pangan",
    )

    st.markdown(
        "- **Harga tinggi, volatilitas rendah:** wilayah yang cenderung jauh dari "
        "sentra produksi, sehingga harga mahal tetapi pergerakannya relatif tenang.\n"
        "- **Harga rendah, volatilitas tinggi:** wilayah sentra produksi yang harga "
        "hariannya mudah bergejolak mengikuti musim panen.\n"
        "- **Lonjakan sangat sering:** lebih banyak ditemui di Gorontalo dan Jambi; "
        "segmen ini paling perlu diwaspadai."
    )


elif page == "Analisis & rekomendasi":
    st.title("Profil klaster dan rekomendasi kebijakan")
    st.markdown(
        "Tiap klaster punya karakter yang berbeda, sehingga membutuhkan intervensi "
        "yang berbeda pula."
    )

    for cluster_id in cluster_order:
        info = clusters[cluster_id]
        with st.container(border=True):
            st.subheader(f"Klaster {cluster_id} — {info['narrative']}")
            st.caption(f"{info['n_provinces']} provinsi · profil {info['label']}")

            left, right = st.columns([3, 2])
            with left:
                st.markdown("**Anggota provinsi**")
                st.write(", ".join(info["provinces"]))
            with right:
                st.markdown("**Rata-rata indikator**")
                st.write(f"- Harga median: **Rp {info['median_price']:,.0f}**")
                st.write(f"- Volatilitas (CV): **{info['cv']:.3f}**")
                st.write(f"- Frekuensi lonjakan: **{info['spike_freq'] * 100:.2f}%** hari")

            st.success(f"**Rekomendasi:** {info['recommendation']}")

    st.subheader("Tabel data lengkap")
    table = (
        province[
            ["Province_Name", "Narasi", "median_mean_price", "cv_price_mean", "spike_freq_mean"]
        ]
        .rename(columns={
            "Province_Name": "Provinsi",
            "Narasi": "Segmen",
            "median_mean_price": "Harga median (Rp)",
            "cv_price_mean": "Volatilitas (CV)",
            "spike_freq_mean": "Frekuensi lonjakan",
        })
        .sort_values(["Segmen", "Provinsi"])
    )
    st.dataframe(
        table,
        hide_index=True,
        width="stretch",
        column_config={
            "Harga median (Rp)": st.column_config.NumberColumn(format="%,.0f"),
            "Volatilitas (CV)": st.column_config.NumberColumn(format="%.3f"),
            "Frekuensi lonjakan": st.column_config.NumberColumn(format="percent"),
        },
        alt="Tabel level harga, volatilitas, dan frekuensi lonjakan tiap provinsi",
    )


elif page == "Validasi & tren":
    st.title("Validasi model dan tren lonjakan")

    stability = config.get("stability")
    st.subheader("Seberapa stabil hasil klaster?")
    if stability:
        st.markdown(
            "Klaster diuji dengan *bootstrap*: provinsi disampel ulang berkali-kali, "
            "di-klaster lagi, lalu hasilnya dibandingkan dengan klaster awal memakai "
            "**Adjusted Rand Index (ARI)**. Nilai 1 berarti selalu identik, 0 berarti "
            "acak. Ambang praktis yang umum dipakai adalah 0,75."
        )
        with st.container(horizontal=True):
            st.metric("Rata-rata ARI", f"{stability['k_final_mean_ari']:.3f}", border=True)
            st.metric("Putaran bootstrap", stability["n_bootstrap"], border=True)
            st.metric("Kesimpulan", stability["interpretation"], border=True)

        plot_path = MODEL_DIR / "stability_plot.png"
        if plot_path.exists():
            st.image(str(plot_path),
                     caption=f"Stabilitas klaster (bootstrap {stability['n_bootstrap']} kali)",
                     alt="Grafik stabilitas: boxplot ARI per nilai k dan histogram ARI untuk k final")
        else:
            st.info("Grafik stabilitas belum tersedia. Jalankan `python main.py`.")

        by_k = pd.DataFrame(stability["by_k"]).rename(columns={
            "k": "k", "mean_ari": "Rata-rata ARI", "std_ari": "Simpangan baku",
            "min_ari": "ARI minimum", "n_runs": "Jumlah putaran",
        })
        st.dataframe(by_k, hide_index=True, width="content",
                     alt="Tabel rata-rata ARI untuk setiap jumlah klaster")
    else:
        st.info("Data stabilitas belum ada. Jalankan `python main.py` lebih dulu.")

    st.subheader("Tren frekuensi lonjakan per komoditas")
    trend = load_spike_trend()
    if trend is not None:
        st.markdown(
            "Garis menunjukkan proporsi hari dengan lonjakan harga (perubahan lebih "
            "dari 5% sehari) untuk tiap komoditas, dihitung per bulan. Komoditas "
            "dengan garis paling naik-turun adalah yang paling sensitif."
        )
        fig = px.line(
            trend,
            x="month",
            y="is_spike",
            color="Commodity_Name",
            labels={"month": "Bulan", "is_spike": "Frekuensi lonjakan",
                    "Commodity_Name": "Komoditas"},
        )
        fig.update_layout(template="plotly_white", height=480,
                          legend_title_text="Komoditas")
        fig.update_yaxes(tickformat=".0%")
        st.plotly_chart(
            fig,
            alt="Garis tren frekuensi lonjakan harga bulanan untuk sepuluh komoditas pangan",
        )
    else:
        st.info("Data tren belum ada. Jalankan `python main.py` lebih dulu.")


st.divider()
st.caption("Dibuat untuk Ujian Presentasi Project Data Science — Desember 2026.")
