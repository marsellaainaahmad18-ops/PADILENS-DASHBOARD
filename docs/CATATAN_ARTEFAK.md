# Catatan asal artefak

## Dari mana isi folder `artifacts/`

Isi `artifacts/` dibuat dengan menjalankan `notebook/padilens_analisis.ipynb` dari awal sampai Langkah 13. Lingkungannya:

- Python 3.9
- scikit-learn 1.6.1, timm 1.0.30
- torch 2.8 (CPU)
- data RiceLeafBD yang sama (1.560 foto)

Notebook Anda dijalankan di Mac dengan torch 2.2.2. Hasil kedua run dibandingkan lewat bagian "RINGKASAN PADILENS" di output notebook Anda.

## Hasil perbandingan

**Sama persis:**

- audit: 1.560 → 1.429 foto, 1.413 grup
- split: 997 / 216 / 216
- seluruh Kruskal-Wallis, PERMANOVA, dan PERMDISP
- nested CV untuk B0, M1, M2, M3, dan M5
- hasil uji B0, M1, M2, dan M5
- kontras M2 vs M1
- robustness M1
- robustness M5 untuk gelap dan terang
- seluruh cakupan conformal dan ukuran himpunan, termasuk per kelas

**Sedikit berbeda.** Semua yang berbeda bergantung pada fitur DINOv3 hasil ekstraksi:

| Angka | Notebook Anda | Artefak ZIP |
|---|---|---|
| Nested CV M4 (Macro-F1) | 0,9286 ± 0,0106 | 0,9277 ± 0,0092 |
| Uji M3 (Macro-F1) | 0,9322 | 0,9361 |
| Uji M4 (Macro-F1) | 0,9343 | 0,9382 |
| Kontras M3 vs M1: selisih, p Holm | 0,0741; 0,0117 | 0,0779; 0,0094 |
| Kontras M3 vs M2: selisih | −0,0059 | −0,0020 |
| Kontras M5 vs M4: selisih | 0,0034 | −0,0005 |
| Robustness M5 blur: perubahan | −0,1156 | −0,1110 |
| Ambang q (α = 0,05; 0,10) | 0,5198; 0,3143 | 0,5195; 0,3144 |

**Kesimpulan tidak berubah:**

- M5 tetap terpilih.
- Hanya kontras DINO vs M1 yang nyata.
- Kontras lainnya tidak nyata.
- Cakupan conformal empiris tetap 0,866 pada α = 0,10.

**Penyebab yang paling mungkin.** Ada perbedaan numerik kecil di operasi PyTorch antarversi dan antarplatform pada DINOv3. Ekstraksi DINOv2 menghasilkan angka yang sama.

## Yang perlu dilakukan

Untuk paper dan presentasi, gunakan angka dari notebook Anda. Supaya dashboard menampilkan angka yang sama:

1. Jalankan notebook ini, yang sudah berisi Langkah 13, di laptop Anda. Cache lama Anda akan dipakai ulang.
2. Salin `hasil_padilens/dashboard_artifacts/` ke `artifacts/`. Langkahnya ada di README bagian 3.

Langkah 13 tidak mengubah metode. Langkah ini hanya menyimpan:

- hasil yang sudah dihitung
- parameter model dalam format `.npz`
- foto contoh berukuran kecil
