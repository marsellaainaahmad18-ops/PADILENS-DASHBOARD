import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import CLASS_ID, MODEL_DIM, MODEL_LABEL, art
from core.data import csv, meta, require
from views.common import codes
from core.theme import esc, fnum, h2, html_table, note, page_header, show

GROUPS = [("Statistik warna", "rgb_|hsv_|lab_", 27, "Rata-rata, simpangan baku, dan kemencengan tiap kanal RGB, HSV, dan CIELAB pada piksel daun."),
          ("Proporsi warna", "prop_", 3, "Porsi piksel hijau, kuning, dan cokelat (berdasarkan hue, hanya piksel dengan saturasi > 0,2)."),
          ("Tekstur GLCM", "glcm_", 10, "Contrast, dissimilarity, homogeneity, energy, correlation dari matriks ko-okurensi 32 tingkat abu-abu, jarak 1 dan 3, rata-rata 4 arah."),
          ("Tekstur LBP", "lbp", 28, "Histogram Local Binary Pattern uniform: P = 8, R = 1 (10 bin) dan P = 16, R = 2 (18 bin), dihitung pada piksel daun.")]


def _flow(steps, dark_last=True):
    cells = "".join(f'<div class="pl-step{" dark" if (dark_last and i == len(steps) - 1) else ""}"><div class="k">{esc(k)}</div><div class="t">{esc(t)}</div><div class="d">{d}</div></div>'
                    for i, (k, t, d) in enumerate(steps))
    st.markdown(f'<div class="pl-flow">{cells}</div>', unsafe_allow_html=True)


@st.cache_data(show_spinner=False, max_entries=8)
def _hc_vector(path):
    from PIL import Image
    from core.model import citra_kerja_img, fitur_klasik_img
    f = fitur_klasik_img(citra_kerja_img(Image.open(path)))
    f.pop("_mask_share")
    return f


def render():
    require(["meta.json", "samples.csv", "model_portable.npz"])
    M = meta()
    page_header("05", "Representasi fitur", "Bagaimana foto diubah menjadi vektor angka",
                "Klasifier tidak melihat foto secara langsung. Setiap foto diubah dulu menjadi vektor angka dengan beberapa cara berbeda, lalu vektor itu yang dipelajari "
                "regresi logistik. Halaman ini menjelaskan isi tiap vektor dan dimensinya.")

    h2("Alur dari foto ke prediksi")
    st.markdown('<div class="pl-stage">Jalur A — fitur klasik (M1)</div>', unsafe_allow_html=True)
    _flow([("A1", "Foto asli", "Orientasi EXIF dibetulkan, dikonversi ke RGB."),
           ("A2", "Citra kerja 448 px", "Sisi terpanjang diubah ke 448 piksel (bilinear)."),
           ("A3", "Mask daun HSV", "H ≤ 0,50; S > 0,12; 0,12 < V < 0,98. Bila < 5% piksel, seluruh foto dipakai."),
           ("A4", "68 fitur", "Warna, proporsi warna, GLCM, dan LBP pada area daun.")])
    st.markdown('<div class="pl-stage">Jalur B — fitur DINO (M2–M4)</div>', unsafe_allow_html=True)
    _flow([("B1", "Citra kerja 448 px", "Sama dengan jalur A."),
           ("B2", "Kanvas 224 × 224", "Sisi terpanjang 224 (bikubik), sisa kanvas diisi warna rata-rata ImageNet, lalu dinormalisasi."),
           ("B3", "ViT-S beku", "DINOv2 (patch 14 → 16 × 16 token) atau DINOv3 (patch 16 → 14 × 14 = 196 token). Bobot tidak dilatih ulang."),
           ("B4", "Token → vektor", "CLS = ringkasan global (384). DINOv3 lokal: rata-rata dan maksimum 196 token patch, masing-masing 384.")])
    st.markdown('<div class="pl-stage">Jalur C — fusi dan klasifikasi (M5, model terpilih)</div>', unsafe_allow_html=True)
    _flow([("C1", "Gabung", "68 fitur klasik + 1.152 fitur DINOv3 (CLS, mean, max) = 1.220 fitur."),
           ("C2", "BlockScaler", "Tiap fitur dibakukan (z-score), lalu tiap blok dikali 1/√d: 1/√68 ≈ 0,121 dan 1/√1152 ≈ 0,029."),
           ("C3", "Regresi logistik", "Multinomial, C dan class_weight dipilih dengan CV di dalam data pengembangan."),
           ("C4", "Peluang 4 kelas", "Softmax; urutan kelas: " + ", ".join(CLASS_ID[k] for k in M["kelas"]) + ".")])
    note("Tanpa pembobotan blok, 1.152 fitur DINO akan mendominasi 68 fitur klasik hanya karena jumlahnya lebih banyak. Dengan bobot 1/√d, "
         "setiap blok punya total varians yang sama (= 1), sehingga kontribusinya ditentukan oleh isi informasinya, bukan jumlah kolomnya.", kind="method", head="Mengapa BlockScaler")

    ada = codes()
    h2(f"{len(ada)} representasi yang dibandingkan")
    rows = [("B0", "Metadata foto", "log lebar, log tinggi, rasio lebar/tinggi", "Mengukur seberapa jauh ukuran foto saja bisa menebak kelas (deteksi bias sumber)."),
            ("M1", "Warna + tekstur", "68 fitur klasik (jalur A)", "Fitur yang dapat ditafsirkan; dipakai juga di uji statistika."),
            ("M2", "DINOv2 global", "token CLS vit_small_patch14_dinov2.lvd142m", "Representasi umum dari model swa-supervisi."),
            ("M3", "DINOv3 global", "token CLS vit_small_patch16_dinov3.lvd1689m", "Generasi DINO yang lebih baru, ukuran sama."),
            ("M4", "DINOv3 global + lokal", "CLS ⊕ mean patch ⊕ max patch", "Menambahkan informasi lokal: bercak kecil dapat muncul di token maksimum."),
            ("M5", "Fusi", "M1 ⊕ M4 dengan BlockScaler", "Menggabungkan fitur yang dapat ditafsirkan dengan fitur DINO."),
            ("M6", "YOLO26 global", "vektor sebelum lapisan klasifikasi yolo26l-cls (CNN, pralatih ImageNet)", "Wakil CNN modern sebagai pembanding fitur klasik dan DINOv3.")]
    rows = [r for r in rows if r[0] in ada]
    df = pd.DataFrame([{"Kode": c, "Representasi": n, "Isi vektor": i, "Dimensi": MODEL_DIM[c], "Alasan": a} for c, n, i, a in rows])
    c1, c2 = st.columns([1.5, 1], gap="large")
    with c1:
        html_table(df, num_cols=("Dimensi",), highlight=lambda r: r.Kode == M["terbaik_code"], fmt={"Dimensi": lambda v: f"{v:,}".replace(",", ".")})
    with c2:
        fig = go.Figure(go.Bar(x=[MODEL_DIM[c] for c in ada], y=[f"{c} {MODEL_LABEL[c]}" for c in ada], orientation="h",
                               marker_color=["#203D32" if c == M["terbaik_code"] else "#A8B9A0" for c in ada], text=[MODEL_DIM[c] for c in ada], textposition="outside", cliponaxis=False))
        fig.update_layout(xaxis=dict(title="Jumlah dimensi", range=[0, 1550]), yaxis=dict(autorange="reversed"), margin=dict(l=170, r=40, t=20, b=55))
        show(fig, height=360, key="rep_dim")

    h2("Fitur klasik secara rinci")
    cols = st.columns(4)
    for col, (n, pre, d, ds) in zip(cols, GROUPS):
        col.markdown(f'<div class="pl-step" style="height:100%"><div class="k">{d} fitur</div><div class="t">{esc(n)}</div><div class="d">{esc(ds)}</div></div>', unsafe_allow_html=True)

    h2("Coba: vektor dari satu foto", "Pilih satu foto contoh. Fitur klasik dihitung langsung dengan kode yang sama seperti notebook. Vektor DINOv3 dihitung hanya bila diminta, karena perlu memuat model.")
    smp = csv("samples.csv")
    i = st.selectbox("Foto contoh", range(len(smp)), format_func=lambda j: f"{CLASS_ID[smp.kelas[j]]} — {smp.file[j][:30]}", key="rep_smp")
    r = smp.iloc[i]; path = art(r["sample"])
    c1, c2 = st.columns([1, 2], gap="large")
    with c1:
        st.image(path, width="stretch")
    with c2:
        f = _hc_vector(path)
        names = M["nama_fitur_klasik"]
        vec = pd.DataFrame({"fitur": names, "nilai": [f[k] for k in names]})
        vec["kelompok"] = [next(g for g, pre, _, _ in GROUPS if any(n.startswith(p) for p in pre.split("|"))) for n in vec.fitur]
        g = st.radio("Kelompok", [g[0] for g in GROUPS], horizontal=True, key="rep_grp")
        v = vec[vec.kelompok == g]
        fig = go.Figure(go.Bar(x=v.fitur, y=v.nilai, marker_color="#52785B", hovertemplate="%{x}: %{y:.4f}<extra></extra>"))
        fig.update_layout(title=f"{g}: {len(v)} angka dari vektor 68 dimensi", xaxis=dict(tickangle=-60, tickfont=dict(size=9)), margin=dict(b=130))
        show(fig, height=330, key="rep_vec")
        st.caption("Ini nilai mentah sebelum dibakukan. Skala tiap fitur berbeda, itulah sebabnya BlockScaler membakukan setiap kolom sebelum klasifikasi.")
    if st.button("Hitung vektor DINOv3 untuk foto ini", key="rep_dino", icon=":material/memory:"):
        from PIL import Image
        from core import model as Mo
        with st.spinner("Memuat DINOv3 dan menghitung token..."):
            cls, mn, mx = Mo.fitur_dalam(M["model_id"]["DINOv3"], [Mo.citra_kerja_img(Image.open(path))])
        st.session_state["rep_dino_out"] = (i, cls[0], mn[0], mx[0])
    out = st.session_state.get("rep_dino_out")
    if out and out[0] == i:
        _, cls, mn, mx = out
        fig = go.Figure()
        for y, n, c in ((cls, "CLS (global)", "#203D32"), (mn, "Rata-rata patch", "#52785B"), (mx, "Maksimum patch", "#D5B568")):
            fig.add_scatter(x=np.arange(1, 385), y=y, mode="lines", name=n, line=dict(color=c, width=1.3))
        fig.update_layout(title="Tiga blok vektor DINOv3 (masing-masing 384 dimensi)", xaxis_title="Indeks dimensi", yaxis_title="Nilai")
        show(fig, height=330, key="rep_dino_plot")
        note("Setiap dimensi DINO tidak punya arti yang dapat diberi nama seperti 'warna kuning'. Maknanya muncul dari kombinasi banyak dimensi. "
             "Karena itu dashboard ini tidak menampilkan peta perhatian atau heatmap: model tidak dilatih untuk itu, dan gambar semacam itu mudah disalahartikan.", kind="caveat")
