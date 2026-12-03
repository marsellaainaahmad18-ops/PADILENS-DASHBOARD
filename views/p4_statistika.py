import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import CLASS_COLOR, CLASS_ID, CLASSES
from core.data import csv, meta, permanova, require
from core.theme import esc, fint, fnum, h2, html_table, note, page_header, show
from views.common import download_csv

EFFECT_ID = {"large": "besar", "medium": "sedang", "small": "kecil", "negligible": "diabaikan"}
EFFECT_COLOR = {"large": "#203D32", "medium": "#52785B", "small": "#A8B9A0", "negligible": "#DCE2D8"}
GROUP_ID = {"Colour statistics": "Statistik warna", "Colour proportions": "Proporsi warna", "GLCM": "Tekstur GLCM", "LBP": "Tekstur LBP"}


@st.cache_data(show_spinner=False)
def inference_features():
    """Fitur klasik untuk data inferensi: data pengembangan, satu foto per grup (sama dengan notebook Langkah 6)."""
    fh = csv("features_handcrafted.csv").copy(); idx = csv("image_index.csv")
    fh["file"] = idx.file.values
    keep = csv("pca_scores.csv")[["kelas", "file"]]
    return fh.merge(keep, on=["kelas", "file"], how="inner")


def render():
    require(["features_handcrafted.csv", "image_index.csv", "pca_scores.csv", "table_kruskal_wallis.csv", "dunn_holm_all.csv", "permanova.json",
             "pca_variance.csv", "pca_loadings.csv", "meta.json"])
    N = meta()["n_inferensi"]
    page_header("04", "Analisis statistika", "Apakah warna dan tekstur berbeda antarkelas?",
                f"Semua uji di halaman ini memakai 68 fitur klasik pada data pengembangan, dengan satu foto per grup (N = {fint(N)}) agar pengamatan mendekati independen. "
                "Data kalibrasi dan uji tidak disentuh.")
    X = inference_features(); kw = csv("table_kruskal_wallis.csv")
    feats = kw.feature.tolist()
    t1, t2, t3, t4 = st.tabs(["Statistik deskriptif", "Kruskal-Wallis & Dunn-Holm", "PERMANOVA & PERMDISP", "PCA"])

    with t1:
        note("Melihat sebaran setiap fitur per kelas sebelum diuji. Median dan rentang antarkuartil (IQR) dipakai karena banyak fitur tidak berdistribusi normal.", kind="method", head="Tujuan")
        c1, c2 = st.columns([1, 2.2], gap="large")
        with c1:
            grp = st.selectbox("Kelompok fitur", list(GROUP_ID), format_func=GROUP_ID.get, key="st_grp")
            opts = kw[kw.group == grp].sort_values("eps2", ascending=False).feature.tolist()
            f = st.selectbox("Fitur", opts, key="st_feat")
            r = kw.set_index("feature").loc[f]
            st.markdown(f"Kruskal-Wallis: H = {fnum(r.H, 1)}, p Holm = {r.p_holm:.2e}, ε² = {fnum(r.eps2)} ({EFFECT_ID[r.effect]})")
        with c2:
            fig = go.Figure()
            for k in CLASSES:
                fig.add_box(y=X[X.kelas == k][f], name=CLASS_ID[k], marker_color=CLASS_COLOR[k], boxpoints="outliers", line_width=1.5,
                            hovertemplate=CLASS_ID[k] + ": %{y:.4f}<extra></extra>")
            fig.update_layout(title=f"Sebaran {f} per kelas", showlegend=False, yaxis_title=f)
            show(fig, height=340, key="st_box")
        desc = X.groupby("kelas")[f].describe()[["count", "mean", "std", "25%", "50%", "75%"]].reindex(CLASSES)
        desc.index = [CLASS_ID[k] for k in desc.index]
        desc = desc.reset_index().rename(columns={"index": "Kelas", "count": "n", "mean": "Rata-rata", "std": "Simp. baku", "25%": "Q1", "50%": "Median", "75%": "Q3"})
        html_table(desc, num_cols=("n", "Rata-rata", "Simp. baku", "Q1", "Median", "Q3"), fmt={c: (lambda v: fnum(v, 4)) for c in ("Rata-rata", "Simp. baku", "Q1", "Median", "Q3")} | {"n": fint})
        h2("Korelasi antarfitur", "Korelasi Spearman di dalam kelompok fitur terpilih. Korelasi tinggi berarti beberapa fitur membawa informasi yang mirip.")
        cols = kw[kw.group == grp].feature.tolist()
        C = X[cols].corr(method="spearman")
        fig = go.Figure(go.Heatmap(z=C.values, x=cols, y=cols, zmin=-1, zmax=1, colorscale=[[0, "#956544"], [0.5, "#F5F6F0"], [1, "#203D32"]],
                                   colorbar=dict(title="ρ"), hovertemplate="%{x} × %{y}: ρ = %{z:.2f}<extra></extra>"))
        fig.update_layout(height=max(360, 16 * len(cols) + 120), xaxis=dict(tickangle=-60, tickfont=dict(size=9)), yaxis=dict(tickfont=dict(size=9), autorange="reversed"), margin=dict(l=150, b=150))
        show(fig, key="st_corr")
        hi = (C.where(np.triu(np.ones(C.shape, bool), 1)).abs() > 0.8).sum().sum()
        note(f"Ada {int(hi)} pasangan fitur dengan |ρ| > 0,8 dalam kelompok ini. Uji univariat tetap sah, tetapi hasilnya tidak saling bebas; karena itu digunakan juga uji multivariat (PERMANOVA).")
        download_csv(X.drop(columns=["file"]), "padilens_fitur_klasik_inferensi.csv", "Unduh fitur klasik (N inferensi)")

    with t2:
        note("Kruskal-Wallis menguji H₀ bahwa sebaran satu fitur sama di keempat kelas, berbasis peringkat sehingga tidak menuntut normalitas. "
             "Karena 68 fitur diuji sekaligus, p-value dikoreksi dengan Holm. Ukuran efek ε² = H(N+1)/(N²−1): < 0,01 diabaikan, 0,01–0,06 kecil, 0,06–0,14 sedang, > 0,14 besar.",
             kind="method", head="Tujuan dan cara membaca")
        c1, c2, c3 = st.columns(3)
        g_sel = c1.multiselect("Kelompok fitur", list(GROUP_ID), default=list(GROUP_ID), format_func=GROUP_ID.get, key="kw_grp")
        sig = c2.selectbox("Signifikansi (p Holm)", ["Semua", "p < 0,05", "p ≥ 0,05"], key="kw_sig")
        eff = c3.multiselect("Ukuran efek", list(EFFECT_ID), default=[e for e in EFFECT_ID if e in kw.effect.unique()], format_func=EFFECT_ID.get, key="kw_eff")
        k2 = kw[kw.group.isin(g_sel) & kw.effect.isin(eff)]
        if sig == "p < 0,05":
            k2 = k2[k2.p_holm < 0.05]
        elif sig == "p ≥ 0,05":
            k2 = k2[k2.p_holm >= 0.05]
        if k2.empty:
            st.info("Tidak ada fitur yang memenuhi filter ini. Semua fitur nyata setelah koreksi Holm, jadi filter p ≥ 0,05 selalu kosong.")
        else:
            k2 = k2.sort_values("eps2")
            fig = go.Figure(go.Bar(x=k2.eps2, y=k2.feature, orientation="h", marker_color=[EFFECT_COLOR[e] for e in k2.effect],
                                   customdata=np.c_[k2.H, k2.p_holm, [EFFECT_ID[e] for e in k2.effect], [GROUP_ID[g] for g in k2.group]],
                                   hovertemplate="<b>%{y}</b><br>%{customdata[3]}<br>ε² = %{x:.3f} (%{customdata[2]})<br>H = %{customdata[0]:.1f}<br>p Holm = %{customdata[1]:.2e}<extra></extra>"))
            for e, v in (("kecil", 0.01), ("sedang", 0.06), ("besar", 0.14)):
                fig.add_vline(x=v, line_dash="dot", line_color="#8A968E", line_width=1, annotation_text=e, annotation_position="top", annotation_font_size=10)
            fig.update_layout(xaxis_title="Ukuran efek ε²", height=max(320, 15 * len(k2) + 90), yaxis=dict(tickfont=dict(size=10)), margin=dict(l=170, t=40))
            show(fig, key="kw_bar")
            st.markdown(" ".join(f'<span class="pl-chip"><i style="background:{EFFECT_COLOR[e]}"></i>efek {EFFECT_ID[e]}</span>' for e in ["large", "medium", "small"]), unsafe_allow_html=True)
            tab = k2.sort_values("eps2", ascending=False).assign(Kelompok=lambda d: d.group.map(GROUP_ID), Efek=lambda d: d.effect.map(EFFECT_ID),
                                                                 Keputusan=lambda d: np.where(d.p_holm < 0.05, "Tolak H₀", "Gagal tolak H₀"))
            st.dataframe(tab[["feature", "Kelompok", "H", "p", "p_holm", "eps2", "Efek", "Keputusan"]].rename(columns={"feature": "Fitur", "p_holm": "p Holm", "eps2": "ε²"}),
                         hide_index=True, width="stretch", height=300,
                         column_config={"H": st.column_config.NumberColumn(format="%.2f"), "p": st.column_config.NumberColumn(format="%.2e"),
                                        "p Holm": st.column_config.NumberColumn(format="%.2e"), "ε²": st.column_config.NumberColumn(format="%.3f")})
            download_csv(tab.drop(columns=["Kelompok", "Efek"]), "padilens_kruskal_wallis.csv", "Unduh hasil Kruskal-Wallis")
        nsig = int((kw.p_holm < 0.05).sum())
        note(f"{nsig} dari {len(kw)} fitur berbeda nyata antarkelas, dan {int((kw.effect == 'large').sum())} di antaranya berefek besar. Dengan N = {fint(N)}, "
             "efek kecil pun mudah menjadi nyata, sehingga ukuran efek lebih informatif daripada p-value. Fitur warna hue (hsv_H_mean) dan kanal b* (kuning-biru) paling membedakan kelas.")

        h2("Uji lanjut Dunn-Holm", "Pasangan kelas mana yang berbeda untuk fitur terpilih. Angka di sel = p-value Dunn setelah koreksi Holm di dalam fitur tersebut.")
        dun = csv("dunn_holm_all.csv")
        fd = st.selectbox("Fitur untuk uji Dunn", kw.sort_values("eps2", ascending=False).feature.tolist(), key="dunn_feat")
        d = dun[dun.feature == fd]
        Mx = pd.DataFrame(np.nan, index=CLASSES, columns=CLASSES)
        for r in d.itertuples():
            Mx.loc[r.class_a, r.class_b] = r.p_holm; Mx.loc[r.class_b, r.class_a] = r.p_holm
        lab = [CLASS_ID[k] for k in CLASSES]
        txt = [[("" if np.isnan(v) else (f"{v:.1e}" if v < 0.001 else fnum(v, 3))) for v in row] for row in Mx.values]
        c1, c2 = st.columns([1.3, 1], gap="large")
        with c1:
            fig = go.Figure(go.Heatmap(z=np.where(np.isnan(Mx.values), None, (Mx.values < 0.05).astype(float)), x=lab, y=lab, text=txt, texttemplate="%{text}",
                                       colorscale=[[0, "#F7F0DE"], [1, "#A8B9A0"]], showscale=False, zmin=0, zmax=1, hovertemplate="%{y} vs %{x}: p Holm %{text}<extra></extra>"))
            fig.update_layout(yaxis=dict(autorange="reversed"), title=f"p Holm Dunn — {fd}", margin=dict(l=150))
            show(fig, height=320, key="dunn_hm")
        with c2:
            ns = d[d.p_holm >= 0.05]
            st.markdown('<span class="pl-chip"><i style="background:#A8B9A0"></i>berbeda nyata (p &lt; 0,05)</span><span class="pl-chip"><i style="background:#F7F0DE"></i>tidak nyata</span>', unsafe_allow_html=True)
            if ns.empty:
                note(f"Untuk {esc(fd)}, keenam pasangan kelas berbeda nyata.")
            else:
                note(f"Untuk {esc(fd)}, pasangan yang <b>tidak</b> berbeda nyata: " + "; ".join(f"{CLASS_ID[a]} – {CLASS_ID[b]} (p = {fnum(p)})" for a, b, p in zip(ns.class_a, ns.class_b, ns.p_holm)) + ".")
        download_csv(dun, "padilens_dunn_holm.csv", "Unduh semua hasil Dunn-Holm")

    with t3:
        pm = permanova()
        note("PERMANOVA menguji apakah pusat (centroid) keempat kelas berbeda di ruang 68 fitur yang dibakukan, dengan jarak Euclidean dan p-value dari permutasi. "
             "PERMDISP menguji apakah sebaran jarak ke pusat kelas sama. PERMANOVA sensitif terhadap perbedaan sebaran, sehingga keduanya harus dibaca bersama.",
             kind="method", head="Tujuan")
        nperm = meta()["n_perm"]
        c1, c2 = st.columns(2, gap="large")
        with c1:
            html_table(pd.DataFrame([
                {"Uji": "PERMANOVA", "Statistik": f"pseudo-F = {fnum(pm['pseudo_F'], 1)}", "R²": fnum(pm["R2"]), "p (permutasi)": fnum(pm["p"], 3)},
                {"Uji": "PERMDISP", "Statistik": f"F = {fnum(pm['PERMDISP_F'], 1)}", "R²": "—", "p (permutasi)": fnum(pm["PERMDISP_p"], 3)}]),
                num_cols=("R²", "p (permutasi)"))
            st.caption(f"{nperm} permutasi; p terkecil yang mungkin = 1/({nperm}+1) ≈ {fnum(1 / (nperm + 1), 3)}. N = {fint(N)}.")
        with c2:
            md = pm["median_dispersion"]; ks = [CLASS_ID[k] for k in CLASSES]
            fig = go.Figure(go.Bar(x=ks, y=[md[k] for k in ks], marker_color=[CLASS_COLOR[k] for k in CLASSES], text=[fnum(md[k], 2) for k in ks], textposition="outside"))
            fig.update_layout(title="Median jarak ke pusat kelas (PERMDISP)", yaxis_title="Jarak Euclidean", showlegend=False)
            show(fig, height=290, key="pm_disp")
        note(f"Kelas menjelaskan sekitar {fnum(pm['R2'] * 100, 1)}% keragaman fitur, dan perbedaan pusat kelas nyata. Namun PERMDISP juga nyata: "
             "daun sehat jauh lebih seragam daripada bercak cokelat. Jadi hasil PERMANOVA tidak bisa dibaca semata-mata sebagai perbedaan pusat; sebagian berasal dari perbedaan sebaran. "
             "Kesimpulan yang aman: profil warna-tekstur berbeda antarkelas, baik letak maupun keragamannya.", kind="caveat", head="Interpretasi hati-hati")

    with t4:
        note("PCA meringkas 68 fitur yang dibakukan menjadi beberapa komponen yang menjelaskan variasi terbesar. Di sini PCA hanya untuk eksplorasi visual, bukan bukti signifikansi.", kind="method", head="Tujuan")
        ev = csv("pca_variance.csv"); sc = csv("pca_scores.csv"); ld = csv("pca_loadings.csv")
        c1, c2 = st.columns([1, 1.5], gap="large")
        with c1:
            e = ev.head(15)
            fig = go.Figure()
            fig.add_bar(x=e.component, y=e.explained_variance_ratio, name="Per komponen", marker_color="#A8B9A0")
            fig.add_scatter(x=e.component, y=e.explained_variance_ratio.cumsum(), name="Kumulatif", mode="lines+markers", line=dict(color="#203D32", width=2), marker=dict(size=8))
            fig.update_layout(title="Scree plot (15 komponen pertama)", xaxis_title="Komponen", yaxis=dict(title="Proporsi varians", tickformat=".0%"))
            show(fig, height=340, key="pca_scree")
            cum = ev.explained_variance_ratio.cumsum()
            st.caption(f"PC1 {fnum(ev.explained_variance_ratio[0] * 100, 1)}%, PC2 {fnum(ev.explained_variance_ratio[1] * 100, 1)}%. "
                       f"{int((cum < 0.8).sum()) + 1} komponen dibutuhkan untuk 80% varians.")
        with c2:
            a1, a2 = st.columns(2)
            px_ = a1.selectbox("Sumbu X", ["PC1", "PC2", "PC3"], index=0, key="pca_x"); py_ = a2.selectbox("Sumbu Y", ["PC1", "PC2", "PC3"], index=1, key="pca_y")
            fig = go.Figure()
            for k in CLASSES:
                d = sc[sc.kelas == k]
                fig.add_scatter(x=d[px_], y=d[py_], mode="markers", name=CLASS_ID[k], text=d.file,
                                marker=dict(color=CLASS_COLOR[k], size=8, opacity=.65, line=dict(color="#fff", width=1)),
                                hovertemplate=CLASS_ID[k] + "<br>" + px_ + " %{x:.2f}, " + py_ + " %{y:.2f}<br>%{text}<extra></extra>")
            fig.update_layout(title="Skor PCA", xaxis_title=px_, yaxis_title=py_)
            show(fig, height=380, key="pca_score")
        pc = st.radio("Loading komponen", ["PC1", "PC2", "PC3"], horizontal=True, key="pca_ld")
        l2 = ld.assign(a=ld[pc].abs()).sort_values("a", ascending=False).head(15).sort_values(pc)
        fig = go.Figure(go.Bar(x=l2[pc], y=l2.feature, orientation="h", marker_color=np.where(l2[pc] > 0, "#52785B", "#956544")))
        fig.update_layout(title=f"15 loading terbesar (nilai absolut) pada {pc}", xaxis_title="Loading", height=420, margin=dict(l=170))
        show(fig, key="pca_load")
        note("Daun sehat cenderung mengumpul di satu sisi PC1–PC2, sedangkan tiga kelas penyakit lebih tumpang tindih. Dua komponen pertama hanya menjelaskan sekitar 44% varians, "
             "jadi tumpang tindih di plot dua dimensi belum tentu berarti kelas tidak dapat dipisahkan di ruang fitur lengkap.")
        download_csv(sc, "padilens_pca_scores.csv", "Unduh skor PCA")
