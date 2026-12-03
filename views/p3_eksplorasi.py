import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import CLASS_COLOR, CLASS_ID, CLASSES, SET_ID, art
from core.data import csv, meta, require
from core.theme import esc, fint, fnum, h2, html_table, note, page_header, show, square
from views.common import download_csv


def render():
    require(["image_index.csv", "raw_audit.csv", "table_audit.csv", "table_split.csv", "gallery.csv", "mask_examples.csv", "meta.json"])
    S = meta()["summary"]
    page_header("03", "Eksplorasi data", "Data sebelum dan sesudah audit",
                "Sebelum dianalisis, foto diperiksa dari salinan identik, label yang saling bertentangan, dan foto yang nyaris sama. "
                "Halaman ini juga memperlihatkan kualitas foto dan pola yang berpotensi menjadi bias sumber.")

    idx = csv("image_index.csv"); raw = csv("raw_audit.csv")
    with st.container(border=True):
        c1, c2 = st.columns(2)
        f_cls = c1.multiselect("Kelas", CLASSES, default=CLASSES, format_func=lambda k: CLASS_ID[k], key="ex_cls")
        f_set = c2.multiselect("Bagian data", list(SET_ID), default=list(SET_ID), format_func=lambda k: SET_ID[k], key="ex_set")
    sel = idx[idx.kelas.isin(f_cls) & idx.set.isin(f_set)]
    if sel.empty:
        st.info("Tidak ada foto untuk kombinasi filter ini. Pilih minimal satu kelas dan satu bagian data.")
        return

    # 1. Audit
    h2("1. Audit duplikasi dan konflik label",
       "Salinan identik dicari dengan sidik SHA-256 dari dimensi dan piksel. Bila sidik yang sama muncul di dua kelas, semua fotonya dikeluarkan karena labelnya tidak bisa dipastikan.")
    au = csv("table_audit.csv").rename(columns={"Unnamed: 0": "Kelas", "Initial": "Awal", "After audit": "Setelah audit", "Removed": "Dikeluarkan"})
    dup = raw.groupby("kelas").agg(salinan=("salinan_berlebih", "sum"), konflik=("konflik", "sum"))
    dup.index = [CLASS_ID[k] for k in dup.index]
    au["Salinan berlebih"] = au.Kelas.map(dup.salinan).fillna(dup.salinan.sum()).astype(int)
    au["Foto konflik"] = au.Kelas.map(dup.konflik).fillna(dup.konflik.sum()).astype(int)
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        html_table(au, num_cols=("Awal", "Setelah audit", "Dikeluarkan", "Salinan berlebih", "Foto konflik"), highlight=lambda r: r.Kelas == "Total",
                   fmt={k: fint for k in ("Awal", "Setelah audit", "Dikeluarkan", "Salinan berlebih", "Foto konflik")})
        n_conf_groups = raw[raw.konflik].sha.nunique()
        st.caption(f"Foto konflik berasal dari {n_conf_groups} sidik yang muncul di lebih dari satu kelas.")
    with c2:
        a2 = au[au.Kelas != "Total"]
        fig = go.Figure()
        fig.add_bar(x=a2.Kelas, y=a2["Setelah audit"], name="Dipakai", marker_color="#52785B")
        fig.add_bar(x=a2.Kelas, y=a2["Dikeluarkan"], name="Dikeluarkan", marker_color="#D5B568")
        fig.update_layout(barmode="stack", yaxis_title="Jumlah foto", margin=dict(t=30))
        show(fig, height=270, key="ex_audit")

    # 2. Near-duplicate
    h2("2. Grup foto nyaris sama",
       f"dHash 256 bit dengan ambang Hamming {meta()['ambang_mirip']}. Foto yang terhubung dijadikan satu grup, dan satu grup tidak pernah dipecah ke bagian data yang berbeda.")
    g = idx.groupby("grup").agg(n=("file", "size"), kelas=("kelas", lambda s: ", ".join(sorted({CLASS_ID[k] for k in s}))),
                                set=("set", lambda s: ", ".join(sorted({SET_ID[k] for k in s}))), file=("file", lambda s: " | ".join(s)))
    multi = g[g.n > 1].reset_index()
    c1, c2 = st.columns([1, 2.2], gap="large")
    with c1:
        st.markdown(f"""<div class="pl-statband" style="grid-template-columns:1fr"><div class="pl-stat"><div class="v">{fint(S['n_grup'])}</div><div class="l">Grup dari {fint(S['n_audit'])} foto</div></div>
<div class="pl-stat"><div class="v">{fint(len(multi))}</div><div class="l">Grup berisi lebih dari satu foto</div></div>
<div class="pl-stat"><div class="v">{fint(S['n_grup_lintas'])}</div><div class="l">Grup lintas kelas</div></div></div>""", unsafe_allow_html=True)
    with c2:
        st.dataframe(multi.rename(columns={"grup": "Grup", "n": "Jumlah", "kelas": "Kelas", "set": "Bagian data", "file": "Berkas"}),
                     hide_index=True, width="stretch", height=260)
    note("Jumlah grup yang berisi lebih dari satu foto kecil, tetapi tetap penting: tanpa pengelompokan, foto yang hampir sama bisa masuk ke data latih dan data uji sekaligus, "
         "sehingga skor uji terlihat lebih baik dari kenyataan.")

    # 3. Split
    h2("3. Pembagian data", "StratifiedGroupKFold 20 lipatan: 14 lipatan untuk pengembangan, 3 untuk kalibrasi conformal, dan 3 untuk uji akhir.")
    sp = sel.groupby(["kelas", "set"]).size().unstack(fill_value=0).reindex(index=[k for k in CLASSES if k in f_cls], columns=[s for s in SET_ID if s in f_set], fill_value=0)
    fig = go.Figure()
    for k in sp.index:
        fig.add_bar(x=[SET_ID[s] for s in sp.columns], y=sp.loc[k], name=CLASS_ID[k], marker_color=CLASS_COLOR[k],
                    hovertemplate=CLASS_ID[k] + "<br>%{x}: %{y} foto<extra></extra>")
    fig.update_layout(barmode="group", yaxis_title="Jumlah foto")
    c1, c2 = st.columns([1.6, 1], gap="large")
    with c1:
        show(fig, height=300, key="ex_split")
    with c2:
        prop = (sp / sp.sum(0)).T
        prop.columns = [CLASS_ID[k] for k in prop.columns]; prop.index = [SET_ID[s] for s in prop.index]
        st.markdown("**Proporsi kelas di tiap bagian**")
        st.dataframe(prop.style.format(lambda v: fnum(v * 100, 1) + "%"), width="stretch")
        note("Proporsi kelas hampir sama di ketiga bagian, sehingga pembagian berbasis grup tetap menjaga stratifikasi.")

    # 4. Kualitas
    h2("4. Resolusi, kecerahan, dan ketajaman",
       "Kecerahan = rata-rata nilai V (0–1). Ketajaman = varians Laplacian pada citra abu-abu; makin besar makin tajam.")
    t1, t2 = st.tabs(["Resolusi foto", "Kecerahan dan ketajaman"])
    with t1:
        fig = go.Figure()
        for k in [c for c in CLASSES if c in f_cls]:
            d = sel[sel.kelas == k]
            fig.add_scatter(x=d.w, y=d.h, mode="markers", name=CLASS_ID[k], marker=dict(color=CLASS_COLOR[k], size=8, opacity=.6, line=dict(color="#fff", width=1)),
                            text=d.file, hovertemplate=CLASS_ID[k] + "<br>%{x} × %{y} px<br>%{text}<extra></extra>")
        fig.update_layout(xaxis=dict(title="Lebar (piksel)", tickformat=",d"), yaxis=dict(title="Tinggi (piksel)", tickformat=",d"), separators=",.")
        show(fig, height=380, key="ex_res")
        dsc = csv("table_image_descriptives.csv").rename(columns={"Class": "Kelas", "n": "n", "n_resolutions": "Jumlah resolusi", "most_common_resolution": "Resolusi terbanyak",
                                                                  "share_most_common": "Porsi resolusi terbanyak", "brightness_median": "Median kecerahan", "sharpness_median": "Median ketajaman"})
        html_table(dsc, num_cols=("n", "Jumlah resolusi", "Porsi resolusi terbanyak", "Median kecerahan", "Median ketajaman"),
                   fmt={"Porsi resolusi terbanyak": lambda v: fnum(v * 100, 1) + "%", "Median kecerahan": fnum, "Median ketajaman": lambda v: fnum(v, 1)})
        hl = dsc[dsc.Kelas == "Daun sehat"].iloc[0]
        note(f"Daun sehat hanya punya {int(hl['Jumlah resolusi'])} resolusi, dan {fnum(hl['Porsi resolusi terbanyak'] * 100, 1)}% fotonya berukuran {esc(hl['Resolusi terbanyak'])}. "
             "Kelas lain jauh lebih beragam. Pola seperti ini bisa dipelajari model sebagai jalan pintas, sehingga baseline B0 (hanya ukuran foto) dipakai untuk mengukurnya.",
             kind="caveat", head="Potensi bias sumber")
    with t2:
        c1, c2 = st.columns(2)
        for col, var, title, log in ((c1, "brightness", "Kecerahan", False), (c2, "sharpness", "Ketajaman (skala log)", True)):
            fig = go.Figure()
            for k in [c for c in CLASSES if c in f_cls]:
                fig.add_box(y=sel[sel.kelas == k][var], name=CLASS_ID[k], marker_color=CLASS_COLOR[k], boxpoints="outliers", line_width=1.5)
            fig.update_layout(title=title, showlegend=False, yaxis_type="log" if log else "linear")
            with col:
                show(fig, height=330, key=f"ex_{var}")
        note("Ketajaman berbeda jauh antarkelas, dengan daun sehat paling tajam. Jika model diuji pada foto yang kabur, performanya bisa turun; ini diuji di topik Ketahanan & keraguan.")
    download_csv(sel.drop(columns=["grup"]).assign(set=sel.set.map(SET_ID)), "padilens_indeks_foto.csv", "Unduh indeks foto (sesuai filter)")

    # 5. Galeri
    h2("5. Galeri contoh per kelas", "Foto dipotong persegi di bagian tengah hanya untuk tampilan. Contoh diambil acak (seed 42) dari tiap bagian data.")
    gal = csv("gallery.csv"); gal = gal[gal.kelas.isin(f_cls) & gal.set.isin(f_set)]
    for k in [c for c in CLASSES if c in f_cls]:
        d = gal[gal.kelas == k]
        if d.empty:
            continue
        st.markdown(f"**{CLASS_ID[k]}** <span style='color:#5E6B63;font-size:.85rem'>· {esc(k)}</span>", unsafe_allow_html=True)
        cols = st.columns(6)
        for j, r in enumerate(d.groupby("set", sort=False).head(2).itertuples()):
            cols[j % 6].image(square(art(r.thumb)), caption=SET_ID[r.set], width="stretch")

    # 6. Mask
    h2("6. Praproses: mask area daun",
       "Fitur warna dan tekstur dihitung hanya pada piksel daun. Piksel dianggap daun bila H ≤ 0,50, S > 0,12, dan 0,12 < V < 0,98. "
       "Bila area daun kurang dari 5% foto, seluruh foto dipakai.")
    mk = csv("mask_examples.csv"); mk = mk[mk.kelas.isin(f_cls)]
    for start in range(0, len(mk), 4):
        cols = st.columns(8)
        for j, r in enumerate(mk.iloc[start:start + 4].itertuples()):
            cols[2 * j].image(square(art(r.original), 300), caption=f"{CLASS_ID[r.kelas]} · asli", width="stretch")
            cols[2 * j + 1].image(square(art(r.masked), 300), caption=f"mask · {fnum(r.mask_share * 100, 0)}% piksel", width="stretch")
    share = sel.mask_share
    note(f"Median porsi piksel daun pada foto terpilih {fnum(np.median(share) * 100, 1)}%. Sebanyak {int((share >= 0.999).sum())} foto memakai seluruh citra karena mask terlalu kecil. "
         "Mask berbasis warna ini sederhana: latar hijau seperti rumput dapat ikut terhitung sebagai daun.", kind="caveat")
