"""Pipeline prediksi PadiLens.

Fungsi citra_kerja, mask_daun, fitur_klasik_img, ke_tensor, dan fitur_dalam disalin dari
notebook padilens_analisis.ipynb (Langkah 5, 7, 10, 12) tanpa perubahan logika, supaya
praproses, urutan fitur, dan checkpoint sama persis dengan saat pelatihan.

torch dan timm hanya diimpor saat fungsi prediksi dipanggil, sehingga halaman analisis
tidak perlu memuat model deep learning.
"""
import io
import json
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import stats

from core.config import art

WORK = 448
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


class InvalidImage(Exception):
    pass


# ---------- praproses dan fitur klasik (identik dengan notebook Langkah 5) ----------
def citra_kerja_img(im, sisi=WORK):
    im = ImageOps.exif_transpose(im).convert("RGB")
    s = sisi / max(im.size)
    return im.resize((max(1, round(im.size[0] * s)), max(1, round(im.size[1] * s))), Image.BILINEAR)


def mask_daun(hsv):
    H, S, V = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    m = (H <= 0.50) & (S > 0.12) & (V > 0.12) & (V < 0.98)
    return m if m.mean() >= 0.05 else np.ones_like(m, bool)


def fitur_klasik_img(im):
    from skimage.color import rgb2hsv, rgb2lab
    try:
        from skimage.feature import graycomatrix, graycoprops, local_binary_pattern
    except ImportError:  # scikit-image lama
        from skimage.feature import greycomatrix as graycomatrix, greycoprops as graycoprops, local_binary_pattern
    rgb = np.asarray(im).astype(np.float32) / 255
    hsv = rgb2hsv(rgb)
    lab = rgb2lab(rgb)
    m = mask_daun(hsv)
    f = {}
    for nama, arr, ch in (("rgb", rgb, "RGB"), ("hsv", hsv, "HSV"), ("lab", lab, "Lab")):
        for i, c in enumerate(ch):
            v = arr[..., i][m]
            f[f"{nama}_{c}_mean"] = v.mean(); f[f"{nama}_{c}_std"] = v.std(); f[f"{nama}_{c}_skew"] = stats.skew(v)
    H, S = hsv[..., 0][m], hsv[..., 1][m]
    jenuh = S > 0.2
    f["prop_green"] = float(((H > 0.17) & (H <= 0.50) & jenuh).mean())
    f["prop_yellow"] = float(((H > 0.10) & (H <= 0.17) & jenuh).mean())
    f["prop_brown"] = float(((H <= 0.10) & jenuh).mean())
    g = np.asarray(im.convert("L")); g32 = (g // 8).astype(np.uint8)
    M = graycomatrix(g32, distances=[1, 3], angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4], levels=32, symmetric=True, normed=True)
    for prop in ("contrast", "dissimilarity", "homogeneity", "energy", "correlation"):
        v = graycoprops(M, prop).mean(1); f[f"glcm_{prop}_d1"] = v[0]; f[f"glcm_{prop}_d3"] = v[1]
    for P, Rr in ((8, 1), (16, 2)):
        kode = local_binary_pattern(g, P, Rr, "uniform").astype(int)[m]
        for i, v in enumerate(np.bincount(kode, minlength=P + 2) / max(len(kode), 1)):
            f[f"lbp{P}_{i:02d}"] = v
    f["_mask_share"] = float(m.mean())
    return f


# ---------- fitur DINOv3 (identik dengan notebook Langkah 7) ----------
def _torch():
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    return torch


def ke_tensor(im, s=224):
    torch = _torch()
    k = s / max(im.size)
    im = im.resize((max(1, round(im.size[0] * k)), max(1, round(im.size[1] * k))), Image.BICUBIC)
    kanvas = Image.new("RGB", (s, s), tuple(int(v * 255) for v in MEAN))
    kanvas.paste(im, ((s - im.size[0]) // 2, (s - im.size[1]) // 2))
    return torch.from_numpy(((np.asarray(kanvas).astype(np.float32) / 255 - MEAN) / STD).transpose(2, 0, 1))


@st.cache_resource(show_spinner=False)
def backbone(model_id):
    """Memuat DINOv3 beku dari timm. Bobot publik diunduh dari Hugging Face Hub tanpa token.
    Untuk server tanpa internet, set PADILENS_BACKBONE_CKPT ke berkas bobot timm (.safetensors/.pth)."""
    torch = _torch()
    import timm
    ckpt = os.environ.get("PADILENS_BACKBONE_CKPT")
    if ckpt:
        m = timm.create_model(model_id, pretrained=True, num_classes=0, img_size=224, pretrained_cfg_overlay=dict(file=ckpt))
    else:
        m = timm.create_model(model_id, pretrained=True, num_classes=0, img_size=224)
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def fitur_dalam(model_id, imgs):
    torch = _torch()
    m = backbone(model_id)
    pre = m.num_prefix_tokens
    with torch.inference_mode():
        tok = m.forward_features(torch.stack([ke_tensor(im) for im in imgs]))
        patch = tok[:, pre:]
        return tok[:, 0].numpy(), patch.mean(1).numpy(), patch.max(1).values.numpy()


# ---------- klasifier ----------
class BlockScaler:
    """Definisi yang sama dengan notebook, dipakai bila padilens_model.joblib dibuka."""
    def __init__(self, blocks=None):
        self.blocks = blocks

    def fit(self, X, y=None):
        self.mu_ = X.mean(0); self.sd_ = X.std(0) + 1e-8; self.w_ = np.ones(X.shape[1])
        if self.blocks:
            a = 0
            for d in self.blocks:
                self.w_[a:a + d] = 1 / np.sqrt(d); a += d
        return self

    def transform(self, X):
        return (X - self.mu_) / self.sd_ * self.w_


@st.cache_resource(show_spinner=False)
def load_classifier():
    """Parameter model terpilih dari model_portable.npz (tanpa pickle).
    Isinya: mu, sd, w dari BlockScaler serta coef dan intercept dari LogisticRegression."""
    z = np.load(art("model_portable.npz"), allow_pickle=False)
    with open(art("meta.json"), encoding="utf-8") as f:
        meta = json.load(f)
    clf = {k: z[k] for k in ("mu", "sd", "w", "coef", "intercept")}
    clf["classes"] = [str(c) for c in z["classes"]]
    clf["feature_names"] = meta["nama_fitur_klasik"]
    clf["model_id"] = meta["model_id"]["DINOv3"]
    clf["code"] = meta["terbaik_code"]
    n_expected = len(clf["feature_names"]) + 3 * 384 if clf["code"] == "M5" else None
    if n_expected and clf["mu"].shape[0] != n_expected:
        raise ValueError(f"Dimensi model {clf['mu'].shape[0]} tidak sama dengan {n_expected} fitur yang diharapkan.")
    return clf


def load_joblib_model():
    """Membuka model joblib asli. BlockScaler didaftarkan ke __main__ karena model di-pickle dari notebook."""
    import joblib
    from sklearn.base import BaseEstimator, TransformerMixin

    class _BS(BlockScaler, BaseEstimator, TransformerMixin):
        pass
    _BS.__name__ = "BlockScaler"; _BS.__qualname__ = "BlockScaler"
    main = sys.modules["__main__"]
    if not hasattr(main, "BlockScaler"):
        setattr(main, "BlockScaler", _BS)
    return joblib.load(art("padilens_model.joblib"))


def predict_proba(clf, X):
    Z = (X - clf["mu"]) / clf["sd"] * clf["w"]
    d = Z @ clf["coef"].T + clf["intercept"]
    d = d - d.max(1, keepdims=True)
    e = np.exp(d)
    return e / e.sum(1, keepdims=True)


def open_image(data):
    try:
        im = Image.open(io.BytesIO(data) if isinstance(data, (bytes, bytearray)) else data)
        im.load()
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as e:
        raise InvalidImage("Berkas tidak bisa dibaca sebagai gambar. Pastikan berkas JPG atau PNG yang utuh.") from e
    if min(im.size) < 32:
        raise InvalidImage(f"Ukuran gambar terlalu kecil ({im.size[0]}×{im.size[1]} piksel).")
    return im


def representasi(im_kerja, clf):
    """Sama dengan representasi_dari(TERBAIK, [im]) di notebook untuk M5 Fusion: [fitur klasik | CLS | mean | max]."""
    f = fitur_klasik_img(im_kerja)
    mask_share = f.pop("_mask_share")
    hc = pd.DataFrame([f])[clf["feature_names"]].values.astype(np.float64)
    c, mn, mx = fitur_dalam(clf["model_id"], [im_kerja])
    gl = np.hstack([c, mn, mx]).astype(np.float64)
    return np.hstack([hc, gl]), mask_share, hc[0]


def predict_image(raw_image):
    clf = load_classifier()
    im_kerja = citra_kerja_img(raw_image)
    X, mask_share, hc = representasi(im_kerja, clf)
    if not np.all(np.isfinite(X)):
        # contoh: foto satu warna polos membuat simpangan baku 0 sehingga kemencengan tidak terdefinisi
        raise InvalidImage("Fitur tidak dapat dihitung karena warna foto terlalu seragam (misalnya satu warna polos atau foto hitam-putih). Gunakan foto daun yang sebenarnya.")
    p = predict_proba(clf, X)[0]
    return dict(classes=clf["classes"], proba=p, mask_share=mask_share, work_size=im_kerja.size, handcrafted=hc)


def conformal_set(p, q):
    return (1 - np.asarray(p)) <= q
