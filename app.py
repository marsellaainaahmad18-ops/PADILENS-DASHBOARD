"""PadiLens — dashboard Streamlit.

Jalankan:  streamlit run app.py
"""
import faulthandler
import os
import sys

# Pengaman Mac/Anaconda, sama dengan Langkah 0 notebook: cegah proses mati karena bentrokan pustaka OpenMP
# antara PyTorch dan numpy/scikit-learn. Di macOS, torch harus dimuat PALING AWAL, sebelum numpy dan pandas.
# PADILENS_EAGER_TORCH=1 memaksa cara ini di sistem lain; =0 mematikannya.
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
faulthandler.enable()  # bila proses tetap mati, jejak galatnya tercetak di Terminal
_eager = os.environ.get("PADILENS_EAGER_TORCH", "auto")
if _eager == "1" or (_eager == "auto" and sys.platform == "darwin"):
    try:
        import torch
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    except ImportError:
        pass

import streamlit as st

_ICON = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets", "favicon.png")
st.set_page_config(page_title="PadiLens", page_icon=_ICON if os.path.exists(_ICON) else None,
                   layout="wide", initial_sidebar_state="collapsed")

from core.config import APP_NAME, TAGLINE  # noqa: E402
from core.theme import inject_css, logo  # noqa: E402
from views import m_hasil, p1_overview, p2_deteksi  # noqa: E402

inject_css()

ICON_TXT = {"overview": "space_dashboard", "deteksi": "center_focus_strong", "hasil": "insights"}

PAGES = [
    st.Page(p1_overview.render, title="Beranda", icon=":material/space_dashboard:", url_path="overview", default=True),
    st.Page(p2_deteksi.render, title="Deteksi Penyakit", icon=":material/center_focus_strong:", url_path="deteksi"),
    st.Page(m_hasil.render, title="Hasil Penelitian", icon=":material/insights:", url_path="hasil"),
]
KEYS = ["overview", "deteksi", "hasil"]

from core import config as _cfg  # noqa: E402
_cfg.PAGES_REG.update(dict(zip(KEYS, PAGES)))

nav = st.navigation(PAGES, position="hidden")

with st.container(key="topnav"):
    c0, c1, c2, c3 = st.columns([2.6, 1, 1.25, 1.3], vertical_alignment="center")
    c0.markdown(f'<div class="pl-top">{logo(ring="#D5B568", leaf="#52785B", vein="#F5F6F0")}<div><div class="n">{APP_NAME}</div>'
                f'<div class="t">{TAGLINE}</div></div></div>', unsafe_allow_html=True)
    for col, p, k in zip((c1, c2, c3), PAGES, KEYS):
        with col:
            if p.title == nav.title:
                st.markdown(f'<div class="pl-navon"><span class="ic">{ICON_TXT[k]}</span>{p.title}</div>', unsafe_allow_html=True)
            else:
                st.page_link(p, label=p.title, icon=p.icon)
st.markdown('<div class="pl-topline"></div>', unsafe_allow_html=True)

nav.run()
