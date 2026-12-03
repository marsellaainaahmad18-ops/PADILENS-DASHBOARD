import os

import plotly.graph_objects as go
import streamlit as st

from core.config import CLASS_COLOR, CLASS_ID, CLASSES, MODEL_LABEL, REQUIRED_ANALYSIS, SET_ID, SUBTITLE, TAGLINE, art
from core.data import csv, cv_summary, meta, require, test_summary
from core.knowledge import DISEASES
from core.theme import esc, fint, fnum, h2, html_table, img_uri, note, show, statband
from views.common import codes, page_link


def render():
    require(REQUIRED_ANALYSIS + ["images/hero.jpg"])
    M = meta(); S = M["summary"]; best = M["terbaik_code"]
    cv = cv_summary().set_index("code"); tt = test_summary().set_index("code")
    cf = csv("table_conformal.csv"); cf10 = cf[cf.alpha.round(2) == 0.10].iloc[0]

    st.markdown(f"""
<div class="pl-hero" style="background-image:url('{img_uri(art('images', 'hero.jpg'))}')"><div class="ov"></div><div class="ct">
<div class="eyebrow">Analisis Data Lanjut · Studi kasus daun padi</div>
<h1>PadiLens</h1><div class="tag">{esc(TAGLINE)}</div>
<p>Dashboard ini menyajikan proses lengkap penelitian klasifikasi penyakit daun padi: audit data, uji statistika warna dan tekstur,
perbandingan beberapa representasi fitur, evaluasi dengan nested cross-validation, uji ketahanan, dan himpunan prediksi conformal.</p>
<div class="sub">{esc(SUBTITLE)}</div></div></div>""", unsafe_allow_html=True)

    st.write("")
    c1, c2, _ = st.columns([1.1, 1.3, 3])
    with c1:
        page_link("deteksi", "Deteksi Penyakit", ":material/center_focus_strong:")
    with c2:
        page_link("hasil", "Lihat Hasil Penelitian", ":material/insights:")

    st.write("")
    statband([
        (fint(S["n_awal"]), "Foto awal", "4 folder kelas"),
        (fint(S["n_audit"]), "Foto setelah audit", f"{S['n_salinan']} salinan dan {S['n_konflik']} foto konflik label dikeluarkan"),
        (f"{fnum(cv.loc[best, 'macro_f1_mean'])}", f"Macro-F1 nested CV ({best})", f"simpangan baku {fnum(cv.loc[best, 'macro_f1_sd'])} antarlipatan"),
        (fnum(tt.loc[best, "macro_f1"]), f"Macro-F1 data uji ({best})", f"{fint(S['split']['test'])} foto yang tidak dipakai saat memilih model"),
        (f"{fnum(cf10.empirical_coverage * 100, 1)}%", "Cakupan conformal", "target 90% (α = 0,10)"),
    ])

    left, right = st.columns([1.25, 1], gap="large")
    with left:
        h2("Distribusi data per kelas", "Jumlah foto setelah audit, dibagi menjadi data pengembangan, kalibrasi, dan uji dengan pembagian berbasis grup.")
        sp = csv("table_split.csv").set_index("kelas").drop(index="Total", errors="ignore")
        sp = sp.reindex([CLASS_ID[k] for k in CLASSES])
        fig = go.Figure()
        for col, color in (("development", "#52785B"), ("calibration", "#A8B9A0"), ("test", "#D5B568")):
            fig.add_bar(y=sp.index, x=sp[col], name=SET_ID[col], orientation="h", marker_color=color, marker_line_color="#fff", marker_line_width=1.5,
                        hovertemplate="%{y}<br>" + SET_ID[col] + ": %{x} foto<extra></extra>")
        fig.update_layout(barmode="stack", xaxis_title="Jumlah foto", yaxis=dict(autorange="reversed"), margin=dict(l=150, r=10, t=30, b=55))
        show(fig, height=300, key="ov_split")
        tot = sp.sum(1)
        note(f"Kelas terbesar adalah {esc(tot.idxmax())} ({fint(tot.max())} foto) dan terkecil {esc(tot.idxmin())} ({fint(tot.min())} foto). "
             "Karena ukuran kelas tidak seimbang, model dibandingkan dengan Macro-F1, yaitu rata-rata F1 keempat kelas dengan bobot sama.")
    with right:
        h2("Ringkasan model", f"{len(codes())} representasi fitur memakai klasifier yang sama (regresi logistik).")
        rows = []
        for c in codes():
            rows.append({"Kode": c, "Representasi": MODEL_LABEL[c], "CV Macro-F1": f"{fnum(cv.loc[c, 'macro_f1_mean'])} ± {fnum(cv.loc[c, 'macro_f1_sd'])}",
                         "Uji": fnum(tt.loc[c, "macro_f1"])})
        import pandas as pd
        html_table(pd.DataFrame(rows), num_cols=("CV Macro-F1", "Uji"), highlight=lambda r: r["Kode"] == best)
        note(f"Model akhir dipilih berdasarkan Macro-F1 nested CV tertinggi pada data pengembangan, yaitu <b>{best} {esc(MODEL_LABEL[best])}</b>. "
             "Nilai pada data uji hanya dibaca setelah pilihan dibuat, supaya data uji tetap menjadi penilaian yang jujur. "
             "Di data uji, selisih antara model DINO dan model fusi tidak nyata secara statistik (lihat Hasil Penelitian → Kinerja model).", kind="method",
             head="Cara model dipilih")

    h2("Kelas yang dapat dideteksi", "Model hanya mengenal empat kategori ini. Foto penyakit lain akan tetap dipaksa masuk ke salah satunya, jadi hasilnya perlu dibaca bersama himpunan conformal.")
    gal = csv("gallery.csv")
    cols = st.columns(4)
    for col, k in zip(cols, ["Healthy Leaf", "Brown Spot", "Bacterial Leaf Blight", "Tungro Virus"]):
        d = DISEASES[k]; th = gal[gal.kelas == k].thumb.iloc[0]
        p = art(th)
        col.markdown(f"""<div class="pl-cls"><img src="{img_uri(p) if os.path.exists(p) else ''}" alt="Contoh foto {esc(d['nama'])}">
<div class="b"><div class="nm"><i style="width:.65rem;height:.65rem;border-radius:50%;display:inline-block;background:{CLASS_COLOR[k]}"></i>{esc(d['nama'])}</div>
<div class="en">{esc(k)}</div><div class="ds">{esc(d['ringkas'])}</div></div></div>""", unsafe_allow_html=True)

    h2("Temuan utama")
    kw = csv("table_kruskal_wallis.csv"); top = kw.sort_values("eps2", ascending=False).iloc[0]
    pm = __import__("core.data", fromlist=["permanova"]).permanova()
    con = csv("table_contrasts_test.csv"); rob = csv("table_robustness.csv")
    rb = rob[(rob.model == M["terbaik"]) & (rob.condition.str.startswith("Blur"))].iloc[0]
    rb1 = rob[(rob.model == "M1 Handcrafted") & (rob.condition.str.startswith("Blur"))].iloc[0]
    sig = con[con.p_holm < 0.05]
    f = [
        f"<b>Warna dan tekstur berbeda antarkelas.</b> Seluruh {int((kw.p_holm < 0.05).sum())} dari {len(kw)} fitur klasik berbeda nyata setelah koreksi Holm; "
        f"{int((kw.effect == 'large').sum())} di antaranya berefek besar. Efek terbesar ada pada <code>{esc(top.feature)}</code> (ε² = {fnum(top.eps2)}). "
        f"PERMANOVA juga nyata (R² = {fnum(pm['R2'])}), tetapi PERMDISP ikut nyata sehingga sebagian perbedaan bisa berasal dari sebaran kelas.",
        f"<b>Fitur DINO lebih baik daripada fitur warna-tekstur.</b> Pada data uji, kontras yang nyata setelah Holm hanya: "
        + "; ".join(f"{esc(r.model_A.split()[0])} vs {esc(r.model_B.split()[0])} (selisih {fnum(r['diff'])}, p Holm {fnum(r.p_holm, 4)})" for _, r in sig.iterrows())
        + ". Antarvarian DINO dan antara fusi dengan DINOv3 global+lokal tidak ada beda yang nyata.",
        f"<b>Metadata saja sudah memberi sinyal.</b> Model B0 yang hanya memakai ukuran foto mencapai Macro-F1 nested CV {fnum(cv.loc['B0', 'macro_f1_mean'])}, "
        "jauh di atas tebakan acak (sekitar 0,25). Ini tanda bias sumber: tiap kelas cenderung difoto dengan perangkat atau resolusi tertentu.",
        f"<b>Model lebih tahan terhadap perubahan foto, tetapi tetap turun.</b> Blur menurunkan Macro-F1 M1 sebesar {fnum(-rb1.change)} dan {best} sebesar {fnum(-rb.change)}. "
        f"Pada α = 0,10 cakupan conformal empiris {fnum(cf10.empirical_coverage)}, sedikit di bawah target 0,90, dengan {fnum(cf10['empty'] * 100, 1)}% himpunan kosong.",
    ]
    st.markdown('<div class="pl-panel">' + "".join(f'<div class="pl-finding"><div class="no">{i}</div><div class="tx">{t}</div></div>' for i, t in enumerate(f, 1)) + "</div>",
                unsafe_allow_html=True)
    note("Hasil berasal dari satu dataset publik dengan foto dari sumber yang terbatas. Angka-angka di sini belum tentu berlaku untuk foto sawah lain, kamera lain, atau penyakit selain empat kelas ini.", kind="caveat")

    st.write("")
    with st.expander("Metodologi: alur penelitian, data, metode, batasan, dan referensi", icon=":material/menu_book:"):
        from core.theme import EMBED
        from views import p8_metodologi
        EMBED["on"] = True
        try:
            p8_metodologi.render()
        finally:
            EMBED["on"] = False
