import streamlit as st

from core.config import CLASS_ID, CLASSES
from core.data import meta, require
from core.theme import esc, fint, h2, note, page_header

STEPS = [
    ("Data", [("0", "Persiapan", "Seed 42, pustaka, folder cache dan hasil."),
              ("1", "Audit identik", "SHA-256 atas dimensi + piksel; salinan dibuang, sidik lintas kelas dikeluarkan."),
              ("2", "Grup nyaris sama", "dHash 256 bit, Hamming ≤ 12, komponen terhubung → grup."),
              ("3", "Split berbasis grup", "StratifiedGroupKFold 20: 14 pengembangan / 3 kalibrasi / 3 uji."),
              ("4", "Deskriptif citra", "Resolusi, kecerahan, ketajaman per kelas.")]),
    ("Fitur dan uji statistika", [("5", "Fitur klasik", "Citra kerja 448 px, mask daun HSV, 68 fitur warna-tekstur."),
                                  ("6", "Uji perbedaan", "Kruskal-Wallis + Holm, Dunn-Holm, PERMANOVA, PERMDISP, PCA."),
                                  ("7", "Fitur DINO dan YOLO26", "DINOv2, DINOv3 (ViT-S) dan YOLO26-cls (CNN), semuanya beku.")]),
    ("Pemodelan dan evaluasi", [("8", "Nested CV", "Semua representasi × regresi logistik; 5 lipatan luar × 3 dalam; pilih Macro-F1 tertinggi."),
                                ("9", "Uji akhir", "Macro-F1, paired group bootstrap, McNemar eksak + Holm (5 kontras)."),
                                ("10", "Robustness", "Gelap ×0,6, terang ×1,4, blur r = 2; baseline metadata."),
                                ("11", "Conformal", "Split conformal dari data kalibrasi; α = 0,05; 0,10; 0,20."),
                                ("12", "Simpan model", "Model terpilih + ambang conformal; fungsi prediksi foto baru."),
                                ("13", "Ekspor dashboard", "Menyimpan hasil Langkah 1–12 untuk PadiLens tanpa mengubah metode.")])]

REFS = [
    "Anderson, M. J. (2001). A new method for non-parametric multivariate analysis of variance. Austral Ecology, 26(1), 32–46. doi:10.1111/j.1442-9993.2001.01070.pp.x",
    "Anderson, M. J. (2006). Distance-based tests for homogeneity of multivariate dispersions. Biometrics, 62(1), 245–253. doi:10.1111/j.1541-0420.2005.00440.x",
    "Angelopoulos, A. N., & Bates, S. (2023). Conformal prediction: A gentle introduction. Foundations and Trends in Machine Learning, 16(4), 494–591. doi:10.1561/2200000101",
    "Dietterich, T. G. (1998). Approximate statistical tests for comparing supervised classification learning algorithms. Neural Computation, 10(7), 1895–1923. doi:10.1162/089976698300017197",
    "Dunn, O. J. (1964). Multiple comparisons using rank sums. Technometrics, 6(3), 241–252. doi:10.1080/00401706.1964.10490181",
    "Efron, B. (1979). Bootstrap methods: Another look at the jackknife. The Annals of Statistics, 7(1), 1–26. doi:10.1214/aos/1176344552",
    "Haralick, R. M., Shanmugam, K., & Dinstein, I. (1973). Textural features for image classification. IEEE Transactions on Systems, Man, and Cybernetics, SMC-3(6), 610–621. doi:10.1109/TSMC.1973.4309314",
    "Holm, S. (1979). A simple sequentially rejective multiple test procedure. Scandinavian Journal of Statistics, 6(2), 65–70.",
    "Kapoor, S., & Narayanan, A. (2023). Leakage and the reproducibility crisis in machine-learning-based science. Patterns, 4(9), 100804. doi:10.1016/j.patter.2023.100804",
    "Kruskal, W. H., & Wallis, W. A. (1952). Use of ranks in one-criterion variance analysis. Journal of the American Statistical Association, 47(260), 583–621. doi:10.1080/01621459.1952.10483441",
    "McNemar, Q. (1947). Note on the sampling error of the difference between correlated proportions or percentages. Psychometrika, 12(2), 153–157. doi:10.1007/BF02295996",
    "Ojala, T., Pietikäinen, M., & Mäenpää, T. (2002). Multiresolution gray-scale and rotation invariant texture classification with local binary patterns. IEEE TPAMI, 24(7), 971–987. doi:10.1109/TPAMI.2002.1017623",
    "Oquab, M., Darcet, T., Moutakanni, T., et al. (2024). DINOv2: Learning robust visual features without supervision. Transactions on Machine Learning Research.",
    "Roberts, D. R., Bahn, V., Ciuti, S., et al. (2017). Cross-validation strategies for data with temporal, spatial, hierarchical, or phylogenetic structure. Ecography, 40(8), 913–929. doi:10.1111/ecog.02881",
    "Sethy, P. K., Barpanda, N. K., Rath, A. K., & Behera, S. K. (2020). Deep feature based rice leaf disease identification using support vector machine. Computers and Electronics in Agriculture, 175, 105527. doi:10.1016/j.compag.2020.105527",
    "Siméoni, O., et al. (2025). DINOv3. arXiv preprint arXiv:2508.10104.",
    "Varma, S., & Simon, R. (2006). Bias in error estimation when using cross-validation for model selection. BMC Bioinformatics, 7, 91. doi:10.1186/1471-2105-7-91",
]


def _flow(items, dark=None):
    cells = "".join(f'<div class="pl-step{" dark" if k == dark else ""}"><div class="k">LANGKAH {esc(k)}</div><div class="t">{esc(t)}</div><div class="d">{esc(d)}</div></div>' for k, t, d in items)
    st.markdown(f'<div class="pl-flow">{cells}</div>', unsafe_allow_html=True)


def render():
    require(["meta.json"])
    M = meta(); S = M["summary"]; v = M["versions"]
    page_header("08", "Metodologi", "Klasifikasi penyakit daun padi berbasis vision foundation model",
                "Perbandingan representasi fitur, analisis robustness, dan kuantifikasi ketidakpastian prediksi.")
    h2("Alur penelitian", "Sama dengan urutan langkah di notebook padilens_analisis.ipynb.")
    for stage, items in STEPS:
        st.markdown(f'<div class="pl-stage">{esc(stage)}</div>', unsafe_allow_html=True)
        _flow(items, dark="8" if stage.startswith("Pemodelan") else None)

    c1, c2 = st.columns(2, gap="large")
    with c1:
        h2("Latar belakang")
        st.markdown("Penyakit daun seperti hawar daun bakteri, bercak cokelat, dan tungro dapat menurunkan hasil panen padi. Pemeriksaan visual oleh petugas tidak selalu tersedia, "
                    "sehingga klasifikasi otomatis dari foto ponsel banyak diteliti. Namun banyak studi melaporkan akurasi sangat tinggi tanpa memeriksa kebocoran data "
                    "(foto yang hampir sama di data latih dan uji), tanpa uji statistik antarmodel, dan tanpa ukuran ketidakpastian. "
                    "Model visi swa-supervisi seperti DINOv2 dan DINOv3 menawarkan fitur siap pakai tanpa pelatihan ulang jaringan, tetapi manfaatnya dibandingkan fitur warna-tekstur klasik perlu diuji secara hati-hati.")
        h2("Tujuan")
        st.markdown("1. Menguji apakah fitur warna dan tekstur daun berbeda antarkelas penyakit.\n"
                    "2. Membandingkan fitur klasik dengan fitur DINOv2, DINOv3 (global, lokal, dan fusi), dan YOLO26 dengan klasifier yang sama.\n"
                    "3. Menilai ketahanan model terhadap perubahan cahaya dan fokus, serta bias sumber melalui baseline metadata.\n"
                    "4. Menyajikan ketidakpastian prediksi dalam bentuk himpunan conformal.")
    with c2:
        h2("Data dan variabel")
        st.markdown(f"""<table class="pl-table">
<tr><td><b>Sumber data</b></td><td>RiceLeafBD, Mendeley Data (doi:10.17632/kx9rx8p2mz.1); foto lapangan dari Bangladesh dengan kamera ponsel</td></tr>
<tr><td><b>Jumlah foto</b></td><td>{fint(S['n_awal'])} di arsip; {fint(S['n_audit'])} setelah audit; {fint(S['n_grup'])} grup</td></tr>
<tr><td><b>Unit observasi</b></td><td>Satu foto daun padi</td></tr>
<tr><td><b>Respons (Y)</b></td><td>Label nominal 4 kategori: {", ".join(CLASS_ID[k] for k in CLASSES)}</td></tr>
<tr><td><b>Prediktor (X)</b></td><td>Vektor fitur dari citra (B0: 3, M1: 68, M2–M3: 384, M4: 1.152, M5: 1.220, M6: 1.280). Nama berkas tidak dipakai.</td></tr>
<tr><td><b>Pembagian</b></td><td>Pengembangan {fint(S['split']['development'])}, kalibrasi {fint(S['split']['calibration'])}, uji {fint(S['split']['test'])} (berbasis grup)</td></tr>
<tr><td><b>Metrik utama</b></td><td>Macro-F1 (kelas tidak seimbang)</td></tr></table>""", unsafe_allow_html=True)

    h2("Metode dan alasannya")
    rows = [("Audit SHA-256 dan dHash + grup", "Mencegah foto identik atau nyaris sama berada di data latih dan uji sekaligus (kebocoran data)."),
            ("StratifiedGroupKFold", "Menjaga proporsi kelas sambil memastikan satu grup hanya ada di satu bagian data."),
            ("Kruskal-Wallis, Dunn-Holm", "Uji berbasis peringkat untuk 68 fitur yang umumnya tidak normal; Holm mengendalikan galat tipe I keluarga."),
            ("PERMANOVA dan PERMDISP", "Uji multivariat tanpa asumsi normal; PERMDISP diperlukan karena PERMANOVA peka terhadap perbedaan sebaran."),
            ("PCA", "Eksplorasi visual struktur fitur, bukan dasar inferensi."),
            ("DINOv2/DINOv3 beku", "Fitur umum yang kuat tanpa melatih ulang jaringan; cocok untuk data kecil dan dapat dibandingkan secara adil dengan fitur klasik."),
            ("YOLO26-cls beku", "Wakil CNN modern yang dilatih terawasi pada ImageNet; menjawab pertanyaan apakah CNN memberi fitur yang setara dengan model fondasi."),
            ("Regresi logistik + BlockScaler", "Klasifier yang sama untuk semua representasi, sehingga perbedaan hasil berasal dari fitur; pembobotan blok menyeimbangkan fusi."),
            ("Nested CV", "Pemilihan hiperparameter di lipatan dalam, penilaian di lipatan luar, sehingga skor pengembangan tidak bias optimis."),
            ("Paired group bootstrap, McNemar + Holm", "Selisih antarmodel diuji pada foto yang sama; resampling per grup menghormati struktur data."),
            ("Split conformal", "Mengubah peluang menjadi himpunan kelas dengan jaminan cakupan marginal, tanpa asumsi distribusi.")]
    st.markdown('<table class="pl-table"><thead><tr><th>Metode</th><th>Alasan</th></tr></thead><tbody>' +
                "".join(f"<tr><td><b>{esc(a)}</b></td><td>{esc(b)}</td></tr>" for a, b in rows) + "</tbody></table>", unsafe_allow_html=True)

    h2("Batasan")
    note("<ul style='margin:.2rem 0 0 1rem;padding:0'>"
         "<li>Satu dataset dari satu wilayah; foto setiap kelas cenderung berasal dari sumber atau perangkat tertentu (baseline metadata jauh di atas acak).</li>"
         "<li>Hanya empat kelas. Penyakit lain, kekurangan hara, atau kerusakan hama akan tetap dipetakan ke salah satu kelas ini.</li>"
         "<li>Model tidak menilai tingkat keparahan, luas serangan, atau kondisi satu petak sawah.</li>"
         "<li>Data uji hanya 216 foto, sehingga selisih kecil antarmodel tidak dapat dibedakan secara statistik.</li>"
         "<li>Uji robustness memakai perubahan buatan, bukan foto dari kondisi lapangan baru.</li>"
         "<li>Jaminan conformal bersifat marginal dan bergantung pada asumsi exchangeability; cakupan empiris di data uji sedikit di bawah target.</li>"
         "<li>Mask daun berbasis warna sederhana dan dapat ikut menangkap latar hijau.</li></ul>", kind="danger")

    h2("Reproduksibilitas")
    st.markdown(f"Model DINOv3: `{M['model_id']['DINOv3']}` · DINOv2: `{M['model_id']['DINOv2']}` (timm, bobot publik)"
                + (f" · YOLO26: `{M['model_id']['YOLO']}` (ultralytics). " if "YOLO" in M["model_id"] else ". ") +
                f"Seed {M['seed']}, bootstrap {fint(M['n_boot'])} ulangan, permutasi {fint(M['n_perm'])}. "
                f"Artefak dashboard dibuat dengan Python {v['python']}, scikit-learn {v['sklearn']}, torch {v['torch']}, timm {v['timm']}, numpy {v['numpy']}, pandas {v['pandas']}.")

    h2("Referensi utama")
    st.markdown("\n".join(f"{i}. {r}" for i, r in enumerate(REFS, 1)))
    st.caption("Sumber informasi penyakit di menu Deteksi Penyakit: PhilRice, IRRI, Pacific Pests, Pathogens & Weeds, dan TNAU Agritech Portal (tautan tersedia di halaman tersebut).")
