# Dokumentasi pengujian PadiLens

Pengujian dilakukan di server Linux dengan Python 3.9, Streamlit 1.50, plotly 7.1, torch 2.8 (CPU), timm 1.0.30, dan scikit-learn 1.6.1.
Tampilan diperiksa dengan Chrome headless lewat Playwright. Hasil lengkap ada di `docs/hasil_pengujian.json`; screenshot ada di `docs/screenshots/`.

Tidak ada jaminan aplikasi bebas galat. Bagian terakhir dokumen ini mencatat apa yang **belum** diuji.

## 1. Ringkasan

| Kelompok | Hasil |
|---|---|
| Rangkaian otomatis `tools/test_suite.py` | 42 dari 42 pemeriksaan lulus |
| Tiga menu dan seluruh bagiannya dijalankan dengan `streamlit.testing` (`tools/apptest_all.py`) | 9/9 tanpa exception |
| Delapan halaman dibuka di Chrome (lebar 1440 px), ditambah 3 halaman di lebar 390 px | Tidak ada blok error |
| Prediksi dari browser (halaman Deteksi, contoh foto asli) | Berhasil, sekitar 2–3 detik termasuk memuat model dari cache lokal |
| Unggah foto baru lewat tombol upload di browser (foto bercak cokelat yang bukan foto contoh) | Berhasil, hasil "Bercak cokelat", sekitar 8 detik setelah server baru dinyalakan |
| Unggah berkas rusak lewat browser | Muncul pesan "Berkas tidak bisa dibaca sebagai gambar", tanpa crash |

## 2. Kecocokan angka dengan notebook

- **Ambang conformal.** Ambang q untuk α = 0,05, 0,10, dan 0,20 dihitung ulang dari `calibration_probabilities.csv`. Hasilnya identik dengan `table_conformal.csv` (selisih < 1e-9).
- **Cakupan dan ukuran himpunan.** Cakupan empiris dan rata-rata ukuran himpunan pada data uji dihitung ulang dari peluang tersimpan. Hasilnya identik dengan tabel notebook untuk ketiga α. Halaman 07 juga menampilkan pemeriksaan ini secara langsung di bawah angka-angkanya.
- **Macro-F1 uji.** Macro-F1 keenam model dihitung ulang dari `test_predictions.csv` dan sama dengan `test_summary.csv`.
- **Pemilihan model.** Model terpilih adalah yang Macro-F1 nested CV-nya tertinggi, yaitu M5 (0,9381).
- **Perbandingan dengan output notebook Anda.** Di luar artefak, angka-angka juga dibandingkan dengan output notebook yang Anda unggah. Ada selisih kecil pada angka yang bergantung pada DINOv3; rinciannya di `CATATAN_ARTEFAK.md`.

## 3. Prediksi

- **Kecocokan dengan notebook.** Delapan foto uji asli (2 per kelas) diproses oleh aplikasi. Peluang yang dihasilkan sama dengan peluang yang disimpan notebook, dengan selisih maksimum 1,1e-8.
- **Model portabel dan BlockScaler.** `model_portable.npz` dan `padilens_model.joblib` asli memberi peluang yang identik (selisih 0). Ini sekaligus menguji bahwa BlockScaler dapat dimuat ulang.
- **Urutan kelas.** Urutan kelas di `npz`, `joblib`, dan `meta.json` sama: Bacterial Leaf Blight, Brown Spot, Healthy Leaf, Tungro Virus.

## 4. Kasus tidak normal

| Kasus | Perilaku |
|---|---|
| Berkas bukan gambar, JPEG terpotong, berkas kosong | Ditolak dengan pesan "Berkas tidak bisa dibaca sebagai gambar" |
| Gambar 16 × 16 piksel | Ditolak karena terlalu kecil |
| Foto satu warna polos atau hitam-putih | Ditolak dengan pesan jelas. Tanpa pengaman ini, fitur kemencengan bernilai NaN; notebook pun akan menghasilkan NaN untuk foto seperti ini |
| Foto tanpa area hijau-kuning (mask < 5%) | Memakai seluruh citra, sesuai aturan notebook, dan menampilkan peringatan |
| Folder `artifacts/` kosong | Tiap halaman menampilkan daftar berkas yang dibutuhkan, tanpa crash |
| `model_portable.npz` hilang | Halaman Deteksi menyebut berkas itu; halaman analisis tetap berjalan |
| Filter yang mengosongkan data (misalnya tanpa kelas, atau p ≥ 0,05) | Muncul pesan informasi, tanpa grafik kosong |

## 5. Interaksi yang diuji

- **Eksplorasi:** filter kelas dan bagian data.
- **Statistika:** kelompok fitur, fitur, filter signifikansi dan efek, fitur Dunn, sumbu PCA, dan komponen loading.
- **Evaluasi:** metrik, pilihan model, model untuk confusion matrix, dan normalisasi.
- **Robustness:** pilihan kelas dan model.
- **Conformal:** α = 0,05, 0,10, dan 0,20.
- **Deteksi:** sumber foto, foto contoh, dan α.
- **Representasi:** tombol hitung vektor DINOv3.
- **Tombol unduh:** dirender. Isi berkas berasal dari DataFrame yang sama dengan tabel di halaman.

## 6. Memori dan waktu

Pengukuran di server pengujian (puncak RSS proses):

- **Membuka semua halaman analisis:** sekitar 0,5 GB. torch dan timm tidak diimpor.
- **Setelah prediksi:** sekitar 0,6 GB. Prediksi pertama memakan waktu sekitar 3–4 detik, termasuk memuat DINOv3 dari cache disk. Prediksi berikutnya sekitar 0,2 detik.
- **Server baru:** pada server yang baru dinyalakan, prediksi pertama juga mengunduh bobot DINOv3 sebesar 86 MB. Waktunya bergantung pada jaringan dan belum diukur di server produksi.

Angka memori di atas mencakup overhead alat uji, jadi hanya perkiraan kasar.

## 7. Yang belum diuji

- Deployment nyata di Streamlit Community Cloud atau Hugging Face Spaces, termasuk batas memori dan waktu unduh bobot di sana.
- Menjalankan aplikasi di Mac dengan torch 2.2.2. Pada percobaan pertama di Mac pengguna, proses mati saat memuat DINOv3 ("Connection error"). Perbaikannya, memuat torch paling awal di macOS seperti di notebook, belum bisa diuji di server Linux ini; baru jalur kodenya yang diuji dengan `PADILENS_EAGER_TORCH=1`.
- Foto baru dari luar dataset, misalnya foto sawah Indonesia. Belum ada foto berlabel untuk itu, sehingga perilaku model pada foto seperti ini tidak diketahui.
- Browser selain Chrome (Safari, Firefox), tablet, dan mode gelap sistem operasi. Tampilan memakai tema terang.
- Banyak pengguna bersamaan.
- Pembacaan oleh pembaca layar. Warna kelas selalu disertai label teks, tetapi aksesibilitas tidak diuji secara formal.

## 8. Catatan teknis kecil

- **Pesan 404 di konsol browser.** Saat halaman dibuka langsung lewat URL seperti `/statistika`, konsol browser mencatat 404 untuk `/statistika/_stcore/health`. Ini perilaku bawaan Streamlit saat mencari endpoint dan tidak memengaruhi aplikasi.
- **Font.** Font Plus Jakarta Sans dan DM Serif Display dimuat dari Google Fonts. Tanpa internet, browser memakai font sans-serif bawaan.


## Tambahan: tampilan HP dan tablet

- Diuji di Chrome tanpa kepala dengan emulasi sentuh pada lebar 360, 390 (HP), 768 (tablet), dan 1400 px (desktop), untuk tiga menu dan unggah foto baru sampai hasil muncul.
- Tidak ada exception, dan tidak ada overflow horizontal pada halaman di semua lebar. Tinggi halaman desktop identik dengan sebelum perubahan.
- `tools/test_suite.py` (43 pemeriksaan) dan `tools/apptest_all.py` tetap lulus.
- Meta `viewport-fit`, `theme-color`, dan mode layar penuh terpasang di `<head>` (diperiksa lewat DOM).
- Belum diuji: HP asli (area takik, keyboard layar, Safari iOS, rasa sentuhan), dan layar lipat.
