import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import CLASS_COLOR, CLASS_ID, CLASSES, MODEL_LABEL
from core.data import csv, cv_summary, meta, require, test_summary
from core.theme import esc, fnum, h2, html_table, note, page_header, show
from views.common import codes, download_csv

METRIC = {"macro_f1": "Macro-F1", "balanced_accuracy": "Balanced accuracy", "accuracy": "Akurasi"}


def _short(name):
    return name.split()[0]


def render():
    require(["cv_folds.csv", "test_summary.csv", "test_predictions.csv", "table_contrasts_test.csv", "meta.json"])
    M = meta(); best = M["terbaik_code"]; CODES = codes()
    page_header("06", "Evaluasi model", "Pengembangan dulu, uji belakangan",
                "Model dibandingkan dalam dua tahap yang dipisahkan dengan tegas. Tahap pengembangan memakai nested cross-validation di data pengembangan untuk memilih model. "
                "Tahap uji memakai data uji yang tidak pernah dilihat selama pemilihan, dan selisih antarmodel diuji secara statistik.")

    cv = csv("cv_folds.csv"); cs = cv_summary().set_index("code"); tt = test_summary().set_index("code")
    st.markdown('<div class="pl-stage">Tahap 1 — Pengembangan (nested CV, 5 lipatan luar × 3 lipatan dalam)</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([1, 3])
    met = c1.radio("Metrik", list(METRIC), format_func=METRIC.get, key="ev_met")
    sel = c2.multiselect("Model", CODES, default=CODES, format_func=lambda c: f"{c} {MODEL_LABEL[c]}", key="ev_models")
    sel = [c for c in CODES if c in sel] or CODES
    fig = go.Figure()
    fig.add_scatter(x=[f"{c}" for c in sel], y=[cs.loc[c, f"{met}_mean"] for c in sel], mode="markers", name="Rata-rata ± simp. baku",
                    error_y=dict(type="data", array=[cs.loc[c, f"{met}_sd"] for c in sel], color="#203D32", thickness=1.5, width=6),
                    marker=dict(size=13, color=["#203D32" if c == best else "#52785B" for c in sel], symbol="diamond"),
                    hovertemplate="%{x}: %{y:.4f}<extra>rata-rata</extra>")
    for c in sel:
        d = cv[cv.code == c]
        fig.add_scatter(x=[c] * len(d), y=d[met], mode="markers", showlegend=c == sel[0], name="Lipatan luar",
                        marker=dict(size=7, color="#D5B568", opacity=.8, line=dict(color="#fff", width=1)),
                        customdata=np.c_[d.fold + 1, d.C, d.class_weight.astype(str)],
                        hovertemplate=c + " · lipatan %{customdata[0]}<br>" + METRIC[met] + " %{y:.4f}<br>C = %{customdata[1]}, class_weight = %{customdata[2]}<extra></extra>")
    fig.update_layout(yaxis_title=f"{METRIC[met]} (lipatan luar)", xaxis=dict(tickmode="array", tickvals=sel, ticktext=[f"{c}<br>{MODEL_LABEL[c]}" for c in sel]))
    show(fig, height=380, key="ev_cv")

    c1, c2 = st.columns([1.35, 1], gap="large")
    with c1:
        tab = pd.DataFrame([{"Kode": c, "Representasi": MODEL_LABEL[c],
                             **{METRIC[m]: f"{fnum(cs.loc[c, f'{m}_mean'])} ± {fnum(cs.loc[c, f'{m}_sd'])}" for m in METRIC},
                             "Hiperparameter tersering": cs.loc[c, "most_selected"]} for c in CODES])
        html_table(tab, num_cols=tuple(METRIC.values()), highlight=lambda r: r.Kode == best)
        st.caption("Hiperparameter ditulis sebagai C / class_weight. Grid: C ∈ {0,01; 0,1; 1; 10}, class_weight ∈ {None, balanced}, dipilih ulang di setiap lipatan luar.")
    with c2:
        hp = cv.assign(setting=cv.C.astype(str) + " / " + cv.class_weight.astype(str)).pivot(index="code", columns="fold", values="setting").reindex(CODES)
        hp.columns = [f"Lipatan {i + 1}" for i in hp.columns]
        st.markdown("**Hiperparameter terpilih per lipatan luar**")
        st.dataframe(hp, width="stretch")
    rng_ = cv.groupby("code")[met].agg(lambda s: s.max() - s.min()).reindex(CODES)
    note(f"Berdasarkan Macro-F1 nested CV tertinggi, model yang dipilih adalah <b>{best} {esc(MODEL_LABEL[best])}</b> "
         f"({fnum(cs.loc[best, 'macro_f1_mean'])} ± {fnum(cs.loc[best, 'macro_f1_sd'])}). Selisihnya dengan M4 dan M2 lebih kecil daripada variasi antarlipatan "
         f"(rentang {METRIC[met]} M5 antarlipatan: {fnum(rng_[best])}), jadi keunggulan di tahap ini belum bisa dianggap pasti. "
         "Pemilihan tetap dilakukan di sini, bukan dari data uji, supaya angka uji tidak bias.", kind="insight", head="Alasan pemilihan model akhir")
    download_csv(cv, "padilens_nested_cv_per_lipatan.csv", "Unduh hasil per lipatan")

    st.markdown('<div class="pl-stage">Tahap 2 — Uji akhir (data uji, dibuka setelah model dipilih)</div>', unsafe_allow_html=True)
    pr = csv("test_predictions.csv")
    tt2 = pd.DataFrame([{"Kode": c, "Representasi": MODEL_LABEL[c], "Macro-F1": fnum(tt.loc[c, "macro_f1"]), "Balanced acc.": fnum(tt.loc[c, "balanced_accuracy"]),
                         "Akurasi": fnum(tt.loc[c, "accuracy"]), "C / class_weight (refit)": f"{tt.loc[c, 'C']} / {tt.loc[c, 'class_weight']}"} for c in CODES])
    html_table(tt2, num_cols=("Macro-F1", "Balanced acc.", "Akurasi"), highlight=lambda r: r.Kode == best)
    st.caption(f"Model akhir tiap representasi dilatih ulang pada seluruh data pengembangan dengan CV grup 5 lipatan untuk memilih hiperparameter. n uji = {len(pr)} foto.")

    c1, c2 = st.columns([1, 1.15], gap="large")
    with c1:
        mc = st.selectbox("Model untuk confusion matrix", CODES, index=CODES.index(best), format_func=lambda c: f"{c} {MODEL_LABEL[c]}", key="ev_cm")
        norm = st.toggle("Tampilkan proporsi per baris (recall)", value=False, key="ev_norm")
        cm = pd.crosstab(pd.Categorical(pr.kelas, CLASSES), pd.Categorical(pr[f"pred_{mc}"], CLASSES), dropna=False).values
        z = cm / cm.sum(1, keepdims=True) if norm else cm
        lab = [CLASS_ID[k] for k in CLASSES]
        txt = [[(fnum(v, 2) if norm else str(int(v))) for v in row] for row in z]
        fig = go.Figure(go.Heatmap(z=z, x=lab, y=lab, text=txt, texttemplate="%{text}", colorscale=[[0, "#FFFFFF"], [1, "#52785B"]], showscale=False,
                                   hovertemplate="Asli: %{y}<br>Prediksi: %{x}<br>%{text}<extra></extra>"))
        fig.update_layout(xaxis_title="Prediksi", yaxis=dict(title="Kelas asli", autorange="reversed"), title=f"Confusion matrix {mc}", margin=dict(l=150))
        show(fig, height=360, key="ev_cmfig")
    with c2:
        rec = []
        for c in CODES:
            for k in CLASSES:
                m = pr.kelas == k
                rec.append(dict(code=c, kelas=k, recall=(pr.loc[m, f"pred_{c}"] == k).mean()))
        rec = pd.DataFrame(rec)
        fig = go.Figure()
        for k in CLASSES:
            d = rec[rec.kelas == k]
            fig.add_bar(x=d.code, y=d.recall, name=CLASS_ID[k], marker_color=CLASS_COLOR[k], hovertemplate=CLASS_ID[k] + " · %{x}: recall %{y:.3f}<extra></extra>")
        fig.update_layout(barmode="group", title=dict(text="Recall per kelas (data uji)", y=0.98), yaxis=dict(range=[0, 1.05], title="Recall"), margin=dict(t=90), legend=dict(y=1.08))
        show(fig, height=360, key="ev_rec")
    hl = rec[(rec.kelas == "Healthy Leaf") & rec.code.isin(["M2", "M3", "M4", "M5"])].recall
    rc_mc = rec[rec.code == mc].set_index("kelas").recall; lowk = rc_mc.idxmin()
    off = cm.copy(); np.fill_diagonal(off, 0); a_, b_ = np.unravel_index(off.argmax(), off.shape)
    note(f"Pada {mc}, kesalahan yang paling sering adalah {esc(CLASS_ID[CLASSES[a_]])} yang diprediksi sebagai {esc(CLASS_ID[CLASSES[b_]])} ({int(off.max())} foto). "
         f"Recall daun sehat pada model DINO (M2–M5) berkisar {fnum(hl.min())}–{fnum(hl.max())}, sedangkan recall terendah {mc} ada pada {esc(CLASS_ID[lowk])} ({fnum(rc_mc.min())}).")

    h2("Uji perbedaan antarmodel", f"{len(csv('table_contrasts_test.csv'))} kontras yang direncanakan sejak awal. Selisih Macro-F1 (A − B) dengan CI 95% dari paired group bootstrap (2.000 ulangan, resampling grup foto), "
       "dan uji McNemar eksak pada foto yang hanya benar di salah satu model. p-value McNemar dikoreksi Holm untuk semua kontras tersebut.")
    con = csv("table_contrasts_test.csv")
    lab = [f"{_short(a)} vs {_short(b)}" for a, b in zip(con.model_A, con.model_B)]
    sig = con.p_holm < 0.05
    fig = go.Figure()
    fig.add_vline(x=0, line_color="#26332D", line_width=1)
    fig.add_scatter(x=con["diff"], y=lab, mode="markers", marker=dict(size=12, color=np.where(sig, "#203D32", "#A8B9A0"), symbol="square"),
                    error_x=dict(type="data", symmetric=False, array=con.CI95_high - con["diff"], arrayminus=con["diff"] - con.CI95_low, color="#52785B", thickness=2, width=0),
                    customdata=np.c_[con.CI95_low, con.CI95_high, con.p_holm, con.only_A_correct, con.only_B_correct],
                    hovertemplate="%{y}<br>selisih %{x:.4f}<br>CI 95% [%{customdata[0]:.4f}, %{customdata[1]:.4f}]<br>p Holm %{customdata[2]:.4f}<br>hanya A benar %{customdata[3]}, hanya B benar %{customdata[4]}<extra></extra>",
                    showlegend=False)
    fig.update_layout(xaxis_title="Selisih Macro-F1 uji (A − B)", yaxis=dict(autorange="reversed"), title="Forest plot kontras", margin=dict(l=90))
    c1, c2 = st.columns([1.2, 1], gap="large")
    with c1:
        show(fig, height=330, key="ev_forest")
        st.markdown('<span class="pl-chip"><i style="background:#203D32"></i>nyata setelah Holm</span><span class="pl-chip"><i style="background:#A8B9A0"></i>tidak nyata</span>', unsafe_allow_html=True)
    with c2:
        t = pd.DataFrame({"Kontras": lab, "Selisih": [fnum(v, 4) for v in con["diff"]], "CI 95%": [f"[{fnum(a, 3)}; {fnum(b, 3)}]" for a, b in zip(con.CI95_low, con.CI95_high)],
                          "Hanya A / B benar": [f"{a} / {b}" for a, b in zip(con.only_A_correct, con.only_B_correct)], "p Holm": [fnum(p, 4) for p in con.p_holm],
                          "Kesimpulan": np.where(sig, "A lebih baik", "Tidak ada beda jelas")})
        html_table(t, num_cols=("Selisih", "p Holm"))
    sig_txt = "; ".join(f"{MODEL_LABEL[_short(a)]} lebih baik daripada {MODEL_LABEL[_short(b)]}" for a, b in zip(con.model_A[sig], con.model_B[sig])) or "tidak ada"
    ns_txt = ", ".join(f"{_short(a)} vs {_short(b)}" for a, b in zip(con.model_A[~sig], con.model_B[~sig]))
    note(f"Kontras yang nyata setelah Holm ({int(sig.sum())} dari {len(con)}): {esc(sig_txt)}. "
         f"Kontras lainnya ({esc(ns_txt)}) tidak menunjukkan perbedaan yang dapat dibedakan dari variasi sampel pada {len(pr)} foto uji. "
         f"Dengan kata lain, {best} dipilih karena unggul di tahap pengembangan, bukan karena terbukti lebih baik dari semua model lain di data uji.",
         kind="caveat", head="Kesimpulan yang dapat dipertanggungjawabkan")
    download_csv(con, "padilens_kontras_uji.csv", "Unduh tabel kontras")
