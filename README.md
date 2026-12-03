# PadiLens

**Beyond the Leaf, Beyond the Prediction.**
Rice Leaf Disease Detection, Statistical Analysis, and Predictive Insights.

Dashboard Streamlit untuk project EAS Analisis Data Lanjut
Marsella Amelia (6003252004), Magister Statistika, Institut Teknologi Sepuluh Nopember.

Semua angka, tabel, dan grafik di dashboard dibaca dari hasil notebook `padilens_analisis.ipynb`.
Dashboard tidak melatih ulang model dan tidak membuat data atau peluang buatan.

---

## 1. Isi folder

```
padilens_app/
├── app.py                     # titik masuk: navigasi atas 3 menu
├── requirements.txt
├── .streamlit/config.toml     # tema (warna, font) dan batas unggah 15 MB
├── core/
│   ├── config.py              # palet, label kelas dan model, daftar artefak
│   ├── theme.py               # CSS, template Plotly, komponen tampilan
│   ├── data.py                # pemuat artefak (st.cache_data), ambang conformal
│   ├── model.py               # praproses + fitur + DINOv3 + klasifier (st.cache_resource, torch dimuat saat dibutuhkan)
│   └── knowledge.py           # informasi penyakit dari sumber pertanian (terpisah dari model)
├── views/                     # m_hasil.py (menu Hasil Penelitian), p1–p8 (isi tiap bagian), common.py
├── artifacts/                 # hasil Langkah 13 notebook (CSV, JSON, NPZ, joblib, foto contoh)
├── assets/favicon.png
├── notebook/padilens_analisis.ipynb   # notebook lengkap + Langkah 13 (ekspor)
├── tools/                     # skrip verifikasi, pengujian, screenshot
└── docs/                      # PENGUJIAN.md, CATATAN_ARTEFAK.md, screenshot
```

Tiga menu di bagian atas:
- **Beranda**: ringkasan, angka utama, kelas yang dideteksi, temuan utama, dan metodologi lengkap (panel yang bisa dibuka).
- **Deteksi Penyakit**: unggah foto daun baru (JPG/PNG) atau pilih foto contoh, lalu lihat peluang kelas, himpunan conformal, dan informasi penyakit.
- **Hasil Penelitian**: lima topik yang dipilih lewat tombol: *Data & kualitas foto*, *Uji statistika*, *Kinerja model*, *Ketahanan & keraguan*, *Cara foto jadi angka*. Hanya topik terpilih yang dijalankan, jadi halaman tetap ringan.

---

## 2. Menjalankan di laptop (Mac / Windows, Anaconda)

1. Buka Terminal (Mac) atau Anaconda Prompt (Windows), lalu masuk ke folder ini:
   ```bash
   cd path/ke/padilens_app
   ```
2. Pasang dependensi. Kalau sudah punya lingkungan yang dipakai untuk notebook (torch, timm, scikit-image sudah ada),
   cukup tambahkan Streamlit dan Plotly:
   ```bash
   pip install "streamlit>=1.48,<2" "plotly>=5.20"
   ```
   Untuk lingkungan baru:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan:
   ```bash
   streamlit run app.py
   ```
   Browser akan terbuka di `http://localhost:8501`.

Catatan Mac/Anaconda: `app.py` memasang pengaman OpenMP yang sama dengan Langkah 0 notebook, yaitu `KMP_DUPLICATE_LIB_OK=TRUE`
dan, khusus di macOS, memuat torch paling awal sebelum numpy. Akibatnya di Mac torch ikut dimuat saat aplikasi dibuka
(di Linux tetap dimuat hanya saat prediksi).

**Kalau muncul "Connection error" saat prediksi**, artinya proses Streamlit mati. Lihat jendela Terminal: jejak galatnya
tercetak di sana. Jalankan ulang `streamlit run app.py`. Bila masih terjadi, coba `OMP_NUM_THREADS=1 streamlit run app.py`.

**Pemakaian pertama halaman Deteksi** mengunduh bobot DINOv3 (`timm/vit_small_patch16_dinov3.lvd1689m`, sekitar 86 MB)
dari Hugging Face Hub. Bobot ini publik, jadi tidak perlu login atau token. Kalau notebook sudah pernah dijalankan di laptop yang sama,
bobot diambil dari cache dan tidak diunduh lagi.

---

## 3. Memperbarui artefak dari notebook Anda (disarankan sebelum dipakai untuk paper)

Artefak di folder `artifacts/` pada ZIP ini dibuat dengan menjalankan notebook yang sama di Python 3.9 + scikit-learn 1.6.1.
Hampir semua angka sama persis dengan output notebook Anda, tetapi angka yang bergantung pada fitur DINOv3 (M3, M4, kontras yang
melibatkan keduanya, robustness blur M5) sedikit berbeda karena versi PyTorch berbeda. Rinciannya ada di `docs/CATATAN_ARTEFAK.md`.

Supaya dashboard menampilkan angka yang **persis sama dengan notebook Anda**:

1. Salin `notebook/padilens_analisis.ipynb` ke folder tempat notebook lama Anda (sejajar dengan `data_padi/` dan `cache_padilens/`).
   Notebook ini sama dengan versi Anda, hanya ditambah **Langkah 13 (Ekspor artefak dashboard)** di akhir.
2. *Kernel → Restart & Run All*. Karena `cache_padilens/` sudah ada, fitur dan nested CV tidak dihitung ulang; prosesnya beberapa menit.
3. Hapus isi folder `artifacts/` di dashboard, lalu salin seluruh isi `hasil_padilens/dashboard_artifacts/` ke `artifacts/`.
4. (Opsional) Jalankan `python tools/verify_predictions.py` untuk memastikan peluang aplikasi sama dengan notebook.

Kalau ada berkas yang kurang, setiap halaman akan menyebutkan nama berkas yang dibutuhkan.

Notebook versi terbaru menambahkan **M6 YOLO26 global** (YOLO26l-cls beku + regresi logistik) dan butuh paket tambahan:
`pip install ultralytics`. Paket ini hanya dipakai notebook. Dashboard tidak membutuhkannya selama model terpilih tetap M5.
Kalau suatu saat model terpilih berubah menjadi M6, halaman Deteksi perlu disesuaikan lebih dulu.

---

## 4. Deployment

### Pilihan A — Streamlit Community Cloud (gratis)
1. Unggah folder ini ke repositori GitHub (boleh privat). Folder `artifacts/` ikut diunggah (±11 MB).
2. Di share.streamlit.io pilih repositori, berkas utama `app.py`, dan Python 3.9–3.11 di *Advanced settings*.
3. `requirements.txt` sudah memakai indeks PyTorch CPU sehingga paket torch lebih kecil.

Hal yang perlu diperhatikan:
- **Memori.** Halaman analisis tidak memuat torch (sekitar 0,5 GB RAM proses saat diuji). Setelah halaman Deteksi dipakai,
  DINOv3 ViT-S dimuat sekali dan dibagi oleh semua pengguna lewat `st.cache_resource`; puncak RAM saat pengujian sekitar 0,6 GB.
  Batas memori Community Cloud bisa berubah, jadi periksa dokumentasi Streamlit terbaru bila aplikasi berhenti karena memori.
- **Bobot DINOv3.** Diunduh dari Hugging Face Hub saat prediksi pertama setelah server hidup. Tidak perlu token.
  Bila server tidak boleh mengakses internet, simpan bobot `.safetensors` di server dan isi variabel lingkungan
  `PADILENS_BACKBONE_CKPT` dengan path berkas itu.
- **Tidak ada kredensial di kode.** Aplikasi tidak memerlukan token. Kalau suatu saat diperlukan (misalnya `HF_TOKEN`),
  isi lewat *Secrets* di pengaturan aplikasi atau variabel lingkungan, jangan ditulis di kode. `.streamlit/secrets.toml` sudah ada di `.gitignore`.

### Pilihan B — Hugging Face Spaces atau server sendiri
Gunakan template Streamlit/Docker, salin folder ini, lalu jalankan
`streamlit run app.py --server.port $PORT --server.address 0.0.0.0`.
Variabel lingkungan yang dikenali:

| Variabel | Fungsi |
|---|---|
| `PADILENS_ARTIFACTS` | Lokasi folder artefak bila tidak di `./artifacts` |
| `PADILENS_BACKBONE_CKPT` | Berkas bobot DINOv3 lokal (tanpa unduh) |

---

## 5. Cara kerja prediksi (sama dengan notebook)

1. Orientasi EXIF dibetulkan, foto diubah ke RGB, sisi terpanjang 448 piksel (bilinear).
2. 68 fitur klasik (RGB/HSV/CIELAB, proporsi warna, GLCM, LBP) dihitung pada mask daun HSV.
3. DINOv3 ViT-S beku: input 224 × 224 dengan padding warna rata-rata ImageNet; diambil CLS, rata-rata, dan maksimum token patch (1.152 fitur).
4. Fitur digabung (1.220), dibakukan dengan parameter BlockScaler dari notebook, lalu softmax regresi logistik.
   Parameter dibaca dari `model_portable.npz` (tanpa pickle). `padilens_model.joblib` asli juga disertakan; pengujian memastikan keduanya memberi peluang yang sama.
5. Himpunan conformal: kelas k masuk bila 1 − p(k) ≤ q, dengan q dihitung dari `calibration_probabilities.csv` untuk α = 0,05; 0,10; 0,20.

Batasan model: hanya empat kelas, tidak menilai keparahan, dan peluang model bukan tingkat akurasi untuk satu foto.
Informasi penyakit di halaman Deteksi berasal dari lembar fakta PhilRice, IRRI, Pacific Pests, Pathogens & Weeds, dan TNAU, ditampilkan terpisah dari keluaran model.


## Tampilan di HP dan tablet

Tampilan menyesuaikan lebar layar:

- **HP (sampai 640 px):** navigasi atas jadi satu baris tiga menu, kolom menumpuk, kartu kelas dan KPI tampil 2 x 2, galeri foto 3 per baris, tabel lebar bisa digeser ke samping, foto unggahan dibatasi tingginya, toolbar Plotly disembunyikan di layar sentuh.
- **Tablet (sampai 900 px):** kolom dua dan tiga menumpuk supaya tabel dan grafik tidak kesempitan.
- **Dasar rasa aplikasi:** `viewport-fit=cover` dan warna bilah status disuntikkan ke `<head>` (`core/theme.py`, fungsi `_inject_meta`), kilatan abu-abu saat ketuk dimatikan, `touch-action: manipulation`, kolom isian 16 px di layar sentuh (mencegah iPhone memperbesar halaman sendiri), efek hover hanya untuk perangkat dengan kursor, tombol mengecil sedikit saat ditekan, dan `prefers-reduced-motion` dihormati.
- Desktop tidak berubah.

Tips: untuk mencoba di HP yang satu Wi-Fi dengan komputer, jalankan `streamlit run app.py --server.address 0.0.0.0` lalu buka `http://<alamat-IP-komputer>:8501` di HP.

---

## 6. Pengujian

```bash
python tools/test_suite.py          # 43 pemeriksaan: angka, prediksi, conformal, gambar rusak, artefak hilang, memori
python tools/apptest_all.py         # menjalankan 8 halaman tanpa browser
python tools/verify_predictions.py  # peluang aplikasi vs notebook pada 8 foto asli
```

Hasil dan hal yang belum diuji ada di `docs/PENGUJIAN.md`.
