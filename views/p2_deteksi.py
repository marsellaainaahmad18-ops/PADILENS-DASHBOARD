import hashlib
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from core.config import CLASS_COLOR, CLASS_ID, MODEL_LABEL, REQUIRED_MODEL, art
from core.data import available_alphas, conformal_q, csv, meta, require
from core.knowledge import DISEASES, SOURCES
from core.theme import chip, esc, fnum, h2, note, page_header, show, square


def _run(raw_bytes, name):
    from core import model as M
    key = hashlib.sha1(raw_bytes).hexdigest()
    cache = st.session_state.setdefault("pred_cache", {})
    if key in cache:
        return cache[key]
    im = M.open_image(raw_bytes)
    first = "backbone_loaded" not in st.session_state
    msg = "Memuat DINOv3 dan menghitung fitur. Pemanggilan pertama bisa memakan waktu sekitar satu menit karena bobot model diunduh dan dimuat." if first \
        else "Menghitung fitur warna, tekstur, dan DINOv3..."
    with st.spinner(msg):
        out = M.predict_image(im)
    st.session_state["backbone_loaded"] = True
    out["name"] = name; out["size"] = im.size
    cache[key] = out
    if len(cache) > 12:
        cache.pop(next(iter(cache)))
    return out


def _uncertainty_text(p, s, classes):
    order = np.argsort(p)[::-1]; p1, p2 = p[order[0]], p[order[1]]
    n = int(s.sum())
    if n == 0:
        return ("caveat", "Himpunan kosong",
                f"Tidak ada kelas yang peluangnya cukup tinggi untuk masuk himpunan. Peluang tertinggi hanya {fnum(p1)} untuk "
                f"{esc(CLASS_ID[classes[order[0]]])}. Artinya foto ini berbeda dari pola yang biasa dilihat model, misalnya karena "
                "kualitas foto, latar, atau gejala di luar empat kelas. Hasil sebaiknya tidak dipakai sebelum diperiksa langsung.")
    if n > 1:
        nm = ", ".join(CLASS_ID[classes[i]] for i in np.where(s)[0])
        return ("caveat", "Beberapa kandidat",
                f"Model belum dapat membedakan antara {esc(nm)}. Semua kelas tersebut perlu dipertimbangkan, misalnya dengan melihat gejala "
                "pada beberapa daun lain atau meminta pendapat penyuluh.")
    k = classes[int(np.where(s)[0][0])]
    if k != classes[order[0]]:
        return ("caveat", "Perlu dicek", "Kelas dalam himpunan tidak sama dengan kelas berpeluang tertinggi.")
    gap = p1 - p2
    level = "jelas" if gap >= 0.5 else "cukup jelas" if gap >= 0.2 else "tipis"
    return ("insight", "Satu kandidat",
            f"Himpunan hanya berisi {esc(CLASS_ID[k])}. Peluang kelas ini {fnum(p1)}, selisihnya dengan kandidat kedua "
            f"({esc(CLASS_ID[classes[order[1]]])}, {fnum(p2)}) tergolong {level}. Ini bukan jaminan untuk foto ini secara khusus; "
            "cakupan conformal adalah sifat rata-rata pada banyak foto.")


def _banner_img():
    try:
        g = csv("gallery.csv")
        return art(g[g.kelas == "Brown Spot"].thumb.iloc[1])
    except Exception:  # noqa: BLE001
        return None


def render():
    require(REQUIRED_MODEL + ["samples.csv", "table_conformal.csv"])
    M = meta(); best = M["terbaik_code"]
    page_header("02", "Deteksi penyakit", "Unggah foto daun padi, lihat hasilnya",
                f"Unggah foto satu daun padi atau pilih foto asli dari data uji. Model {best} ({esc(MODEL_LABEL[best])}) memberi peluang untuk empat kelas, "
                "lalu himpunan conformal menunjukkan kelas mana saja yang masih masuk akal pada tingkat cakupan yang dipilih.",
                image=_banner_img())

    left, right = st.columns([1, 1.25], gap="large")
    with left:
        with st.container(border=True):
            src = st.radio("Sumber foto", ["Unggah foto", "Contoh foto asli"], horizontal=True, key="det_src")
            raw, name, sample_row = None, None, None
            if src == "Unggah foto":
                up = st.file_uploader("Foto daun (JPG atau PNG, maks. 15 MB)", type=["jpg", "jpeg", "png"], key="det_up",
                                      help="Gunakan foto satu daun dengan pencahayaan cukup. Foto tidak disimpan oleh aplikasi.")
                if up is not None:
                    raw, name = up.getvalue(), up.name
            else:
                smp = csv("samples.csv")
                labels = [f"{CLASS_ID[r.kelas]} — {r.file[:28]}" for r in smp.itertuples()]
                i = st.selectbox("Foto dari data uji (label asli diketahui)", range(len(smp)), format_func=lambda j: labels[j], key="det_smp")
                sample_row = smp.iloc[i]
                with open(art(sample_row["sample"]), "rb") as f:
                    raw = f.read()
                name = sample_row.file
            alphas = available_alphas()
            a = st.select_slider("Tingkat kesalahan α (target cakupan = 1 − α)", options=alphas, value=0.10 if 0.10 in alphas else alphas[0],
                                 format_func=lambda v: f"α = {fnum(v, 2)} → {int(round((1 - v) * 100))}%", key="det_alpha",
                                 help="Hanya tersedia α yang ambangnya dihitung dari data kalibrasi di notebook: 0,05, 0,10, dan 0,20.")
            q, m_cal = conformal_q(a)
            st.caption(f"Ambang q = {fnum(q, 4)}, dihitung dari {m_cal} foto kalibrasi. Kelas k masuk himpunan bila 1 − p(k) ≤ q, "
                       f"atau setara p(k) ≥ {fnum(1 - q, 4)}.")
        if raw is not None:
            from core import model as Mo
            try:
                prev = Mo.open_image(raw)
                disp = Mo.ImageOps.exif_transpose(prev).convert("RGB"); disp.thumbnail((640, 460))
                st.image(disp, caption=f"{name[:40]} · {prev.size[0]}×{prev.size[1]} piksel")
            except Mo.InvalidImage as e:
                st.error(str(e)); raw = None

    with right:
        if raw is None:
            steps = [("1", "Unggah foto", "Satu daun padi, cukup terang dan tidak buram."),
                     ("2", "Model menghitung", "68 fitur warna-tekstur + fitur DINOv3, lalu regresi logistik."),
                     ("3", "Baca hasilnya", "Peluang tiap kelas, himpunan conformal, dan saran tindak lanjut.")]
            st.markdown('<div class="pl-empty"><div class="hd">Hasil akan muncul di sini</div>' +
                        "".join(f'<div class="st"><span class="no">{n}</span><div><b>{esc(t)}</b><br><span>{esc(d)}</span></div></div>' for n, t, d in steps) +
                        '</div>', unsafe_allow_html=True)
            gal = csv("gallery.csv")
            st.markdown('<div class="pl-sub" style="margin-top:1rem">Empat kelas yang dikenali model:</div>', unsafe_allow_html=True)
            cols = st.columns(4)
            for col, k in zip(cols, ["Healthy Leaf", "Brown Spot", "Bacterial Leaf Blight", "Tungro Virus"]):
                col.image(square(art(gal[gal.kelas == k].thumb.iloc[0]), 240), width="stretch")
                col.markdown(chip(CLASS_ID[k], CLASS_COLOR[k]), unsafe_allow_html=True)
            return
        try:
            out = _run(raw, name)
        except Mo.InvalidImage as e:
            st.warning(str(e))
            return
        except Exception as e:  # noqa: BLE001
            st.error("Prediksi gagal dijalankan.")
            st.markdown(f"Pesan teknis: `{esc(type(e).__name__)}: {esc(str(e)[:300])}`")
            st.markdown("Penyebab yang sering terjadi: torch/timm belum terpasang, bobot DINOv3 tidak dapat diunduh (tidak ada internet), "
                        "atau memori server tidak cukup. Lihat bagian *Deployment* di README.")
            return
        p = out["proba"]; classes = out["classes"]; s = (1 - p) <= q
        order = np.argsort(p)[::-1]; top = classes[order[0]]
        st.markdown(f"""<div class="pl-result"><div class="lbl">Kelas dengan peluang tertinggi</div>
<div class="main"><i style="background:{CLASS_COLOR[top]}"></i>{esc(CLASS_ID[top])}</div>
<div class="pr">Peluang menurut model: <b>{fnum(p[order[0]])}</b> · {esc(top)}</div></div>""", unsafe_allow_html=True)

        fig = go.Figure(go.Bar(
            y=[CLASS_ID[classes[i]] for i in order][::-1], x=[p[i] for i in order][::-1], orientation="h",
            marker_color=[CLASS_COLOR[classes[i]] for i in order][::-1], marker_line_color="#fff", marker_line_width=1,
            text=[fnum(p[i]) for i in order][::-1], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: peluang %{x:.4f}<extra></extra>"))
        fig.add_vline(x=1 - q, line_dash="dash", line_color="#26332D", line_width=1,
                      annotation_text=f"batas masuk himpunan {fnum(1 - q)}", annotation_position="top", annotation_font_size=11)
        fig.update_layout(xaxis=dict(range=[0, 1.12], title="Peluang model (jumlah = 1)"), margin=dict(l=150, r=30, t=34, b=55), showlegend=False)
        show(fig, height=250, key="det_bar")

        h2(f"Himpunan conformal {int(round((1 - a) * 100))}%")
        if s.sum():
            st.markdown("".join(chip(CLASS_ID[classes[i]], CLASS_COLOR[classes[i]]) for i in np.where(s)[0]), unsafe_allow_html=True)
        else:
            st.markdown(chip("Himpunan kosong", "#C9D1C4"), unsafe_allow_html=True)
        kind, head, text = _uncertainty_text(p, s, classes)
        note(text, kind=kind, head=head)
        if out["mask_share"] >= 0.999:
            note("Area daun tidak terdeteksi oleh mask warna (kurang dari 5% piksel), sehingga fitur warna-tekstur dihitung dari seluruh foto, "
                 "sama seperti aturan di notebook. Latar yang dominan dapat memengaruhi hasil.", kind="caveat")
        if sample_row is not None:
            nb = np.array([sample_row["p_" + k] for k in classes])
            st.caption(f"Label asli foto ini: {CLASS_ID[sample_row.kelas]}. Selisih maksimum peluang aplikasi dengan peluang yang tersimpan dari notebook: "
                       f"{np.abs(nb - p).max():.1e}.")

        summary = pd.DataFrame({"kelas": classes, "kelas_id": [CLASS_ID[k] for k in classes], "peluang": p, "dalam_himpunan": s})
        rec = dict(waktu=datetime.now().isoformat(timespec="seconds"), berkas=name, model=f"{best} {MODEL_LABEL[best]}", alpha=a, q=q,
                   kelas_tertinggi=top, himpunan=[classes[i] for i in np.where(s)[0]], peluang={k: float(v) for k, v in zip(classes, p)},
                   catatan="Peluang model, bukan tingkat keyakinan atau akurasi untuk foto ini. Bukan diagnosis.")
        c1, c2 = st.columns(2)
        c1.download_button("Unduh ringkasan (CSV)", summary.to_csv(index=False).encode(), f"padilens_prediksi_{name.rsplit('.', 1)[0]}.csv",
                           "text/csv", icon=":material/download:", width="stretch")
        c2.download_button("Unduh ringkasan (JSON)", json.dumps(rec, indent=1, ensure_ascii=False).encode(), f"padilens_prediksi_{name.rsplit('.', 1)[0]}.json",
                           "application/json", icon=":material/data_object:", width="stretch")

    if raw is None:
        return
    st.divider()
    h2("Informasi penyakit dari sumber pertanian",
       "Bagian ini bukan keluaran model. Isinya ringkasan dari lembar fakta lembaga pertanian, ditampilkan untuk kelas yang masuk himpunan "
       "(atau kelas berpeluang tertinggi bila himpunan kosong). Model tidak menilai tingkat keparahan dan tidak mengenali penyakit di luar empat kelas.")
    show_cls = [classes[i] for i in np.where(s)[0]] or [top]
    tabs = st.tabs([CLASS_ID[k] for k in show_cls])
    for t, k in zip(tabs, show_cls):
        d = DISEASES[k]
        with t:
            st.markdown(f"**{d['nama']}** · *{d['latin']}*")
            c1, c2 = st.columns(2)
            c1.markdown("**Ciri yang umum terlihat**\n\n" + "\n".join(f"- {g}" for g in d["gejala"]))
            c2.markdown("**Tindak lanjut yang dianjurkan**\n\n" + "\n".join(f"- {g}" for g in d["tindakan"]))
            st.caption("Sumber: " + " · ".join(f"[{SOURCES[s_][0]}]({SOURCES[s_][1]})" for s_ in d["sumber"]))
    note("Untuk keputusan pengendalian, terutama penggunaan pestisida, konfirmasikan dengan penyuluh pertanian atau petugas perlindungan tanaman setempat. "
         "Satu foto daun tidak cukup untuk menentukan kondisi satu petak sawah.", kind="danger")
