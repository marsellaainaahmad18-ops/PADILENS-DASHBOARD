import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import CLASS_COLOR, CLASS_ID, CLASSES, MODEL_LABEL, art
from core.data import available_alphas, conformal_q, csv, meta, require, test_summary
from core.theme import chip, esc, fnum, h2, html_table, note, page_header, show, square
from views.common import download_csv

COND_ID = {"Original": "Asli", "Darker (x0.6)": "Lebih gelap (×0,6)", "Brighter (x1.4)": "Lebih terang (×1,4)", "Blur (r=2)": "Blur (radius 2)"}


@st.cache_data(show_spinner=False)
def conformal_on_test(alpha):
    """Menghitung ulang himpunan conformal pada data uji dari peluang yang tersimpan, dengan q dari data kalibrasi."""
    best = meta()["terbaik_code"]; pr = csv("test_predictions.csv")
    P = pr[[f"p_{best}_{k}" for k in CLASSES]].values; y = pr.kelas.values
    q, m = conformal_q(alpha)
    S = (1 - P) <= q
    hit = S[np.arange(len(y)), [CLASSES.index(k) for k in y]]
    return dict(q=q, m=m, S=S, hit=hit, y=y, P=P, size=S.sum(1))


def render():
    require(["table_robustness.csv", "robustness_predictions.csv", "perturbation_examples.csv", "test_predictions.csv", "calibration_probabilities.csv",
             "table_conformal.csv", "conformal_examples.csv", "test_summary.csv", "meta.json"])
    M = meta(); best = M["terbaik_code"]
    page_header("07", "Robustness & uncertainty", "Seberapa tahan model, dan seberapa yakin ia seharusnya",
                "Bagian pertama mengubah foto uji secara terkendali untuk melihat penurunan performa. Bagian kedua memakai split conformal prediction "
                "untuk mengubah peluang model menjadi himpunan kandidat kelas dengan target cakupan tertentu.")
    t1, t2 = st.tabs(["Robustness", "Conformal prediction"])

    with t1:
        rob = csv("table_robustness.csv"); rp = csv("robustness_predictions.csv"); tt = test_summary().set_index("code")
        models = list(dict.fromkeys(rob.model))
        conds = list(COND_ID)
        fig = go.Figure()
        for nm, color in zip(models, ["#A8B9A0", "#203D32"]):
            d = rob[rob.model == nm].set_index("condition").reindex(conds)
            fig.add_bar(x=[COND_ID[c] for c in conds], y=d.macro_f1, name=nm, marker_color=color, text=[fnum(v) for v in d.macro_f1], textposition="outside",
                        customdata=np.c_[d.change, d.CI95_low, d.CI95_high], cliponaxis=False,
                        hovertemplate=nm + "<br>%{x}: %{y:.4f}<br>perubahan %{customdata[0]:.4f}<br>CI 95% [%{customdata[1]:.4f}, %{customdata[2]:.4f}]<extra></extra>")
        fig.add_hline(y=tt.loc["B0", "macro_f1"], line_dash="dash", line_color="#956544", annotation_text=f"Baseline metadata B0 = {fnum(tt.loc['B0', 'macro_f1'])}",
                      annotation_position="top left", annotation_font_size=11, annotation_bgcolor="rgba(255,255,255,.85)")
        fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.08], title="Macro-F1 data uji"), title="Macro-F1 pada foto asli dan foto yang diubah")
        show(fig, height=380, key="rb_bar")
        t = rob[rob.condition != "Original"].copy()
        tab = pd.DataFrame({"Model": t.model, "Kondisi": t.condition.map(COND_ID), "Macro-F1": [fnum(v) for v in t.macro_f1], "Perubahan": [fnum(v) for v in t.change],
                            "CI 95% perubahan": [f"[{fnum(a)}; {fnum(b)}]" for a, b in zip(t.CI95_low, t.CI95_high)],
                            "Kesimpulan": np.where(t.CI95_high < 0, "Turun nyata", "Tidak jelas")})
        html_table(tab, num_cols=("Macro-F1", "Perubahan"))
        st.caption("CI 95% dari paired group bootstrap (2.000 ulangan). 'Turun nyata' berarti seluruh interval berada di bawah nol.")
        r5 = rob[rob.model == M["terbaik"]].set_index("condition"); r1 = rob[rob.model == "M1 Handcrafted"].set_index("condition")
        note(f"Blur adalah gangguan terberat: Macro-F1 M1 turun {fnum(-r1.loc['Blur (r=2)', 'change'])}, sedangkan {best} turun {fnum(-r5.loc['Blur (r=2)', 'change'])}. "
             f"Foto lebih terang hampir tidak berpengaruh pada {best} (perubahan {fnum(r5.loc['Brighter (x1.4)', 'change'])}, CI melewati nol), tetapi menurunkan M1 cukup jauh. "
             "Fitur warna-tekstur memang langsung bergantung pada kecerahan dan ketajaman piksel.")

        h2("Contoh foto yang diubah", "Perubahan diterapkan pada citra kerja 448 piksel, sebelum fitur dihitung.")
        pe = csv("perturbation_examples.csv")
        k = st.selectbox("Kelas", pe.kelas.tolist(), format_func=CLASS_ID.get, key="rb_cls")
        r = pe[pe.kelas == k].iloc[0]
        cols = st.columns(4)
        for col, c in zip(cols, conds):
            pred = None
            if c != "Original":
                q_ = rp[(rp.file == r.file) & (rp.condition == c) & (rp.code == best)]
                pred = q_.pred.iloc[0] if len(q_) else None
            else:
                pr = csv("test_predictions.csv"); q_ = pr[pr.file == r.file]
                pred = q_[f"pred_{best}"].iloc[0] if len(q_) else None
            col.image(square(art(r[c]), 420), caption=f"{COND_ID[c]} · prediksi {best}: {CLASS_ID.get(pred, '—')}", width="stretch")

        h2("Recall per kelas di bawah gangguan")
        mm = st.radio("Model", models, horizontal=True, index=len(models) - 1, key="rb_model")
        code = rp[rp.model == mm].code.iloc[0]
        pr = csv("test_predictions.csv")
        rows = [dict(cond="Original", kelas=kk, recall=(pr[pr.kelas == kk][f"pred_{code}"] == kk).mean()) for kk in CLASSES]
        for c in conds[1:]:
            d = rp[(rp.model == mm) & (rp.condition == c)]
            rows += [dict(cond=c, kelas=kk, recall=(d[d.kelas == kk].pred == kk).mean()) for kk in CLASSES]
        rr = pd.DataFrame(rows)
        fig = go.Figure()
        for kk in CLASSES:
            d = rr[rr.kelas == kk]
            fig.add_scatter(x=[COND_ID[c] for c in d.cond], y=d.recall, mode="lines+markers", name=CLASS_ID[kk], line=dict(color=CLASS_COLOR[kk], width=2), marker=dict(size=9))
        fig.update_layout(yaxis=dict(range=[0, 1.05], title="Recall"), title=f"Recall per kelas — {mm}")
        show(fig, height=330, key="rb_rec")
        note(f"Baseline B0 yang hanya memakai ukuran foto mencapai Macro-F1 uji {fnum(tt.loc['B0', 'macro_f1'])} (nested CV {fnum(M['summary']['b0_cv'])}), di atas tebakan acak sekitar 0,25. "
             "Ini menunjukkan ada informasi sumber foto yang terkait dengan kelas. Uji robustness di sini hanya mensimulasikan perubahan cahaya dan fokus; "
             "foto dari sawah, kamera, atau musim lain belum diuji.", kind="caveat", head="Metadata baseline dan bias sumber")

    with t2:
        note("Ambang q ditentukan dari data kalibrasi: sᵢ = 1 − p(kelas benar), r = ⌈(m+1)(1−α)⌉, q = skor terurut ke-r. Pada foto baru, kelas k masuk himpunan bila 1 − p(k) ≤ q. "
             "Bila data kalibrasi dan data baru sebanding (exchangeable), rata-rata cakupan pada banyak foto paling sedikit 1 − α.", kind="method", head="Cara kerja")
        alphas = available_alphas()
        a = st.select_slider("α", options=alphas, value=0.10 if 0.10 in alphas else alphas[0], format_func=lambda v: f"α = {fnum(v, 2)} (target {int(round((1 - v) * 100))}%)", key="cf_alpha")
        R = conformal_on_test(a); n = len(R["y"])
        tc = csv("table_conformal.csv"); ref = tc[np.isclose(tc.alpha, a)].iloc[0]
        stats = dict(cov=R["hit"].mean(), size=R["size"].mean(), single=(R["size"] == 1).mean(), empty=(R["size"] == 0).mean(), multi=(R["size"] > 1).mean())
        from core.theme import statband
        statband([(fnum(R["q"], 4), "Ambang q", f"dari {R['m']} foto kalibrasi"),
                  (f"{fnum((1 - a) * 100, 0)}% → {fnum(stats['cov'] * 100, 1)}%", "Target vs cakupan empiris", f"{int(R['hit'].sum())} dari {n} foto uji"),
                  (fnum(stats["size"], 3), "Rata-rata ukuran himpunan", "jumlah kelas per foto"),
                  (f"{fnum(stats['single'] * 100, 1)}%", "Himpunan satu kelas", ""),
                  (f"{fnum(stats['empty'] * 100, 1)}%", "Himpunan kosong", f"lebih dari satu kelas: {fnum(stats['multi'] * 100, 1)}%")])
        same = np.isclose(ref.q, R["q"], atol=1e-4) and np.isclose(ref.empirical_coverage, stats["cov"], atol=1e-4) and np.isclose(ref.mean_set_size, stats["size"], atol=1e-4)
        st.caption(("Konsisten dengan tabel conformal notebook." if same else "PERINGATAN: berbeda dengan tabel conformal notebook.") +
                   f" Notebook: q = {fnum(ref.q, 4)}, cakupan = {fnum(ref.empirical_coverage, 4)}, ukuran rata-rata = {fnum(ref.mean_set_size, 4)}.")

        c1, c2 = st.columns(2, gap="large")
        with c1:
            fig = go.Figure()
            fig.add_scatter(x=[1 - v for v in tc.alpha], y=tc.empirical_coverage, mode="lines+markers", name="Empiris (uji)", line=dict(color="#203D32", width=2), marker=dict(size=10))
            fig.add_scatter(x=[0.75, 1.0], y=[0.75, 1.0], mode="lines", name="Cakupan = target", line=dict(color="#8A968E", dash="dash", width=1))
            fig.update_layout(xaxis=dict(title="Target cakupan 1 − α", tickformat=".0%"), yaxis=dict(title="Cakupan empiris", tickformat=".0%", range=[0.65, 1.0]), title="Target vs empiris")
            show(fig, height=320, key="cf_cov")
        with c2:
            vc = pd.Series(R["size"]).value_counts().reindex(range(0, 5), fill_value=0)
            fig = go.Figure(go.Bar(x=[str(i) for i in vc.index], y=vc.values, marker_color=["#D5B568", "#52785B", "#956544", "#956544", "#956544"],
                                   text=vc.values, textposition="outside", cliponaxis=False))
            fig.update_layout(xaxis_title="Jumlah kelas dalam himpunan", yaxis_title="Jumlah foto uji", title="Sebaran ukuran himpunan")
            show(fig, height=320, key="cf_size")
        pc = pd.DataFrame([dict(kelas=k, n=int((R["y"] == k).sum()), cov=R["hit"][R["y"] == k].mean(), size=R["size"][R["y"] == k].mean(),
                                kosong=(R["size"][R["y"] == k] == 0).mean()) for k in CLASSES])
        fig = go.Figure(go.Bar(x=[CLASS_ID[k] for k in pc.kelas], y=pc["cov"], marker_color=[CLASS_COLOR[k] for k in pc.kelas], text=[fnum(v) for v in pc["cov"]], textposition="outside"))
        fig.add_hline(y=1 - a, line_dash="dash", line_color="#26332D", annotation_text=f"target {fnum(1 - a, 2)}", annotation_font_size=11)
        fig.update_layout(yaxis=dict(range=[0, 1.08], title="Cakupan"), title="Cakupan per kelas (data uji)")
        c1, c2 = st.columns([1.3, 1], gap="large")
        with c1:
            show(fig, height=320, key="cf_pc")
        with c2:
            html_table(pd.DataFrame({"Kelas": [CLASS_ID[k] for k in pc.kelas], "n uji": pc.n, "Cakupan": [fnum(v) for v in pc["cov"]],
                                     "Ukuran rata-rata": [fnum(v) for v in pc["size"]], "Kosong": [fnum(v * 100, 1) + "%" for v in pc.kosong]}),
                       num_cols=("n uji", "Cakupan", "Ukuran rata-rata", "Kosong"))
        low = pc.sort_values("cov").iloc[0]
        note(f"Pada α = {fnum(a, 2)}, cakupan empiris {fnum(stats['cov'])} {'di bawah' if stats['cov'] < 1 - a else 'memenuhi'} target {fnum(1 - a, 2)}. "
             f"Cakupan terendah ada pada {esc(CLASS_ID[low.kelas])} ({fnum(low['cov'])}). "
             + (f"Tidak ada himpunan yang berisi lebih dari satu kelas. Ini konsekuensi ambang: kelas masuk himpunan bila p ≥ 1 − q = {fnum(1 - R['q'])}, "
                "dan karena nilai itu di atas 0,5 sementara jumlah keempat peluang = 1, paling banyak satu kelas yang bisa lolos. "
                if 1 - R["q"] > 0.5 else f"Ambang p ≥ {fnum(1 - R['q'])} memungkinkan dua kelas masuk sekaligus; pada data uji porsinya {fnum(stats['multi'] * 100, 1)}%. ")
             + "Himpunan kosong adalah tanda bahwa model ragu, bukan kesalahan aplikasi.")
        note("Target cakupan adalah sifat rata-rata pada banyak foto, bukan jaminan untuk satu foto tertentu. Jaminan juga hanya berlaku marginal (tidak per kelas) "
             "dan hanya bila foto baru berasal dari sumber yang sebanding dengan data kalibrasi. Selisih antara target dan cakupan empiris di sini wajar "
             f"karena data uji hanya {n} foto, dan kalibrasi hanya {R['m']} foto.", kind="danger", head="Batasan")

        h2("Contoh himpunan", "Foto contoh dari data uji, himpunannya dihitung ulang untuk α terpilih.")
        ex = csv("conformal_examples.csv")
        ex = ex.assign(size=[int(((1 - np.array([r["p_" + k] for k in CLASSES])) <= R["q"]).sum()) for _, r in ex.iterrows()])
        kinds = {"Satu kelas": ex[ex["size"] == 1], "Kosong": ex[ex["size"] == 0], "Lebih dari satu kelas": ex[ex["size"] > 1]}
        for title, d in kinds.items():
            st.markdown(f"**{title}**")
            if d.empty:
                st.caption("Tidak ada contoh tersimpan untuk jenis ini pada α terpilih. Pada data uji, himpunan berisi beberapa kelas memang sangat jarang atau tidak ada."
                           if title != "Satu kelas" else "Tidak ada contoh.")
                continue
            cols = st.columns(min(4, len(d)))
            for col, (_, r) in zip(cols, d.head(4).iterrows()):
                p = np.array([r["p_" + k] for k in CLASSES], dtype=float)
                s = (1 - p) <= R["q"]
                with col:
                    st.image(square(art(r["thumb"])), width="stretch")
                    st.markdown(f"<div style='font-size:.8rem'>Label asli: <b>{CLASS_ID[r['kelas']]}</b><br>p tertinggi {fnum(p.max())} ({CLASS_ID[CLASSES[int(p.argmax())]]})</div>"
                                + ("".join(chip(CLASS_ID[CLASSES[j]], CLASS_COLOR[CLASSES[j]]) for j in np.where(s)[0]) or chip("himpunan kosong", "#C9D1C4")),
                                unsafe_allow_html=True)
        download_csv(pd.DataFrame({"kelas": R["y"], "ukuran_himpunan": R["size"], "memuat_kelas_benar": R["hit"],
                                   **{f"dalam_{k}": R["S"][:, j] for j, k in enumerate(CLASSES)}}), f"padilens_conformal_alpha_{a}.csv", "Unduh himpunan conformal data uji")
