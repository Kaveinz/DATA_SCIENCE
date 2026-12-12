# Label dibuat dari perbandingan profil klaster terhadap median seluruh provinsi,
# jadi dua klaster tidak akan pernah dapat label yang sama.

NARRATIVE_BY_TRAIT = {
    (True, False, False): "Zona harga tinggi & stabil",
    (True, False, True): "Zona harga tinggi dengan lonjakan sering",
    (True, True, False): "Zona harga tinggi & bergejolak",
    (True, True, True): "Zona harga tinggi & krisis",
    (False, False, False): "Zona transisi & stabil",
    (False, False, True): "Zona lonjakan sering",
    (False, True, False): "Lumbung pangan bergejolak",
    (False, True, True): "Zona krisis harga",
}

RECOMMENDATION_BY_TRAIT = {
    (True, False, False): (
        "Fokus pada **efisiensi logistik dan subsidi transportasi**. Harga tinggi "
        "lebih karena jarak distribusi yang jauh, bukan kelangkaan pasokan."
    ),
    (True, False, True): (
        "Perkuat **stok penyangga dan pengawasan distribusi**. Harga sudah tinggi "
        "sekaligus rawan lonjakan, sehingga rentan spekulasi."
    ),
    (True, True, False): (
        "Kombinasikan **stabilisasi pasokan dan pemantauan harga ketat**. Harga "
        "tinggi dan fluktuatif sekaligus."
    ),
    (True, True, True): (
        "Prioritaskan **intervensi darurat**: operasi pasar, penyaluran CPP, dan "
        "penindakan penimbunan."
    ),
    (False, False, False): (
        "Cukup lakukan **pemantauan rutin**. Harga relatif stabil dan terkendali, "
        "tidak membutuhkan intervensi besar."
    ),
    (False, False, True): (
        "Pasang **sistem peringatan dini** untuk komoditas yang paling sering "
        "melonjak, meski rata-rata harga masih terkendali."
    ),
    (False, True, False): (
        "Perkuat **Cadangan Pangan Pemerintah (CPP)** dan peringatan dini cuaca. "
        "Harga bergejolak karena fluktuasi produksi musiman."
    ),
    (False, True, True): (
        "Lakukan **operasi pasar darurat** dan penindakan penimbunan. Lonjakan "
        "harga sangat sering (di atas 5% hampir tiap minggu)."
    ),
}


def _price_word(ratio):
    if ratio >= 1.15:
        return "Sangat mahal"
    if ratio >= 1.05:
        return "Mahal"
    if ratio >= 0.95:
        return "Menengah"
    if ratio >= 0.90:
        return "Murah"
    return "Sangat murah"


def _volatility_word(ratio):
    if ratio >= 1.10:
        return "sangat bergejolak"
    if ratio >= 1.02:
        return "bergejolak"
    if ratio <= 0.90:
        return "stabil"
    return "cukup stabil"


def describe_clusters(profile, province):
    price_median = province["median_mean_price"].median()
    vol_median = province["cv_price_mean"].median()
    spike_median = province["spike_freq_mean"].median()

    price_rank = profile["median_mean_price"].rank(ascending=False)
    result = {}
    used_labels = set()

    for cluster_id, row in profile.iterrows():
        price_ratio = row["median_mean_price"] / price_median
        vol_ratio = row["cv_price_mean"] / vol_median
        spike_ratio = row["spike_freq_mean"] / spike_median

        label = f"{_price_word(price_ratio)}, {_volatility_word(vol_ratio)}"
        if spike_ratio >= 1.5:
            label += " dengan lonjakan harga sering"
        if label in used_labels:
            label += f" (peringkat harga #{int(price_rank[cluster_id])})"
        used_labels.add(label)

        traits = (price_ratio >= 1.05, vol_ratio >= 1.02, spike_ratio >= 1.5)
        result[int(cluster_id)] = {
            "label": label,
            "narrative": NARRATIVE_BY_TRAIT.get(traits, "Zona campuran"),
            "price_level": "tinggi" if traits[0] else "rendah",
            "volatility_level": "tinggi" if traits[1] else "rendah",
            "spike_level": "tinggi" if traits[2] else "rendah",
            "recommendation": RECOMMENDATION_BY_TRAIT.get(
                traits,
                "Pantau secara berkala dan sesuaikan intervensi dengan kondisi lapangan.",
            ),
        }

    return result
