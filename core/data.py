"""Pemuat data hasil penelitian. Semua angka dibaca dari artefak notebook, tidak ada data buatan."""
import json
import os

import numpy as np
import pandas as pd
import streamlit as st

from core.config import ART, CLASSES, art


def missing(files):
    return [f for f in files if not os.path.exists(art(f))]


def require(files):
    """Hentikan halaman dengan pesan jelas bila artefak belum tersedia."""
    miss = missing(files)
    if miss:
        st.error("Artefak penelitian belum lengkap, jadi halaman ini belum bisa ditampilkan.")
        st.markdown(
            "Berkas yang belum ada di folder `artifacts/`:\n\n" + "\n".join(f"- `{m}`" for m in miss) +
            "\n\nJalankan notebook `padilens_analisis.ipynb` sampai **Langkah 13 (Ekspor artefak dashboard)**, "
            "lalu salin isi `hasil_padilens/dashboard_artifacts/` ke folder `artifacts/` di proyek ini.")
        st.caption(f"Lokasi folder artefak saat ini: {ART}")
        st.stop()


@st.cache_data(show_spinner=False)
def meta():
    with open(art("meta.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def csv(name):
    df = pd.read_csv(art(name))
    if "class_weight" in df.columns:  # None tersimpan sebagai sel kosong di CSV
        df["class_weight"] = df["class_weight"].fillna("None").astype(str)
    return df


@st.cache_data(show_spinner=False)
def permanova():
    with open(art("permanova.json"), encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(show_spinner=False)
def cv_summary():
    cv = csv("cv_folds.csv")
    g = cv.groupby("code")[["macro_f1", "balanced_accuracy", "accuracy"]]
    out = g.mean().add_suffix("_mean").join(g.std().add_suffix("_sd"))
    sel = cv.assign(setting=cv["C"].astype(str) + " / " + cv["class_weight"].astype(str)).groupby("code")["setting"].agg(lambda s: s.value_counts().index[0])
    return out.join(sel.rename("most_selected")).reset_index()


@st.cache_data(show_spinner=False)
def test_summary():
    return csv("test_summary.csv")


def class_order(df, col="kelas"):
    return df.assign(**{col: pd.Categorical(df[col], CLASSES, ordered=True)}).sort_values(col)


def conformal_q(alpha):
    """Ambang split conformal dari data kalibrasi (sama dengan fungsi ambang_conformal di notebook)."""
    cal = csv("calibration_probabilities.csv")
    p_true = cal.apply(lambda r: r["p_" + r["kelas"]], axis=1).values
    s = 1 - p_true
    m = len(s)
    r = int(np.ceil((m + 1) * (1 - alpha)))
    return (np.inf if r > m else float(np.sort(s)[r - 1])), m


def available_alphas():
    return [float(a) for a in csv("table_conformal.csv")["alpha"].tolist()]
