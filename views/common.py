"""Fungsi bantu yang dipakai beberapa halaman."""
import pandas as pd
import streamlit as st

from core.config import CLASS_ID, CLASSES, MODEL_LABEL, PAGES_REG
from core.data import csv, cv_summary, meta, test_summary
from core.theme import fnum

ID_TO_EN = {v: k for k, v in CLASS_ID.items()}


def to_en(label):
    return ID_TO_EN.get(label, label)


def download_csv(df, name, label="Unduh CSV", key=None):
    st.download_button(label, df.to_csv(index=False).encode("utf-8"), file_name=name, mime="text/csv", key=key or f"dl_{name}",
                       icon=":material/download:")


def page_link(key, label, icon=None):
    p = PAGES_REG.get(key)
    if p is not None:
        st.page_link(p, label=label, icon=icon)


def model_table():
    """Gabungan nested CV (pengembangan) dan test (uji) per model."""
    cv = cv_summary()
    tt = test_summary().set_index("code")
    cv = cv.set_index("code")
    out = pd.DataFrame({
        "Kode": cv.index, "Representasi": [MODEL_LABEL[c] for c in cv.index],
        "CV Macro-F1": [f"{fnum(m)} ± {fnum(s)}" for m, s in zip(cv.macro_f1_mean, cv.macro_f1_sd)],
        "CV balanced acc.": [fnum(v) for v in cv.balanced_accuracy_mean],
        "Uji Macro-F1": [fnum(tt.loc[c, "macro_f1"]) for c in cv.index],
    })
    return out


def codes():
    """Kode model yang ada di artefak (M6 YOLO26 hanya muncul bila notebook versi baru sudah dijalankan)."""
    ada = set(cv_summary().code)
    return [c for c in MODEL_LABEL if c in ada]


def chosen():
    return meta()["terbaik_code"]


def class_counts_after_audit():
    idx = csv("image_index.csv")
    return idx.kelas.value_counts().reindex(CLASSES)
