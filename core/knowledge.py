"""Informasi penyakit dari sumber pertanian. Isi ini TERPISAH dari keluaran model:
model hanya memberi peluang kelas, tidak menilai tingkat keparahan atau penyebab."""

SOURCES = {
    "irri_blb": ("IRRI Rice Knowledge Bank — Bacterial blight", "http://www.knowledgebank.irri.org/training/fact-sheets/pest-management/diseases/item/bacterial-blight"),
    "irri_bs": ("IRRI Rice Knowledge Bank — Brown spot", "http://www.knowledgebank.irri.org/training/fact-sheets/pest-management/diseases/item/brown-spot"),
    "philrice_blb": ("PhilRice — Bacterial Leaf Blight fact sheet", "https://dbmp.philrice.gov.ph/CPD/Stemborer/PDF%20files/Bacterial%20Leaf%20Blight%20fact%20sheet.pdf"),
    "philrice_major": ("PhilRice — Major diseases of the rice plant in the Philippines", "https://www.philrice.gov.ph/wp-content/uploads/2023/02/Major-diseases-of-the-rice-plant-in-the-Philippines.pdf"),
    "ppp_blb": ("Pacific Pests, Pathogens & Weeds — Rice bacterial leaf blight (418)", "https://apps.lucidcentral.org/ppp_v9/pdf/web_mini/rice_bacterial_leaf_blight_418.pdf"),
    "ppp_bs": ("Pacific Pests, Pathogens & Weeds — Rice brown leaf spot (427)", "https://apps.lucidcentral.org/pppw_v10/text/web_full/entities/rice_brown_leaf_spot_427.htm"),
    "ppp_glh": ("Pacific Pests, Pathogens & Weeds — Rice green leafhopper (417)", "https://apps.lucidcentral.org/ppp_v9/pdf/web_mini/rice_green_leafhopper_417.pdf"),
    "tnau_tungro": ("TNAU Agritech Portal — Rice tungro disease", "https://agritech.tnau.ac.in/expert_system/paddy/cpdistungro.html"),
    "irri_diseases": ("IRRI — Rice diseases", "https://rice-diseases.irri.org/contents"),
}

DISEASES = {
    "Bacterial Leaf Blight": dict(
        nama="Hawar daun bakteri", latin="Penyebab: bakteri Xanthomonas oryzae pv. oryzae",
        ringkas="Bercak memanjang di helai daun, biasanya dimulai dari ujung atau tepi daun, mula-mula tampak kebasahan lalu menguning dengan tepi bergelombang.",
        gejala=["Garis kebasahan hingga kekuningan yang mulai dari ujung daun dan meluas ke bawah.",
                "Tepi bercak tidak rata (bergelombang); bagian yang lama mengering menjadi keabu-abuan.",
                "Pada tanaman muda dapat menyebabkan layu (kresek)."],
        tindakan=["Jaga sanitasi lahan: bersihkan gulma, jerami, dan singgang (ratun) yang bisa menjadi sumber bakteri.",
                  "Atur air: genangan dangkal di persemaian dan drainase yang baik di petakan.",
                  "Benamkan tunggul setelah panen dan gunakan varietas tahan yang dianjurkan di daerah setempat.",
                  "Pengendalian kimia umumnya kurang efektif untuk penyakit bakteri ini; konsultasikan dengan penyuluh."],
        sumber=["philrice_blb", "ppp_blb", "irri_diseases"]),
    "Brown Spot": dict(
        nama="Bercak cokelat", latin="Penyebab: jamur Bipolaris oryzae (Cochliobolus miyabeanus)",
        ringkas="Bercak bulat hingga lonjong berwarna cokelat, bagian tengah lebih terang (cokelat muda hingga abu-abu) dengan tepi cokelat gelap.",
        gejala=["Bercak bulat-lonjong sampai sekitar 1 cm, cokelat tua hingga keunguan.",
                "Bercak tua memiliki pusat terang dan tepi cokelat gelap.",
                "Sering berkaitan dengan tanah kurang subur (kekurangan hara) dan kelembapan tinggi."],
        tindakan=["Pastikan pemupukan sesuai anjuran; kekurangan hara (N, P, K, juga silika) memperparah penyakit.",
                  "Gunakan benih sehat; perlakuan benih air panas (±53–54 °C selama 10–12 menit) dianjurkan sebagai pencegahan.",
                  "Gunakan varietas tahan dan bersihkan sisa tanaman setelah panen.",
                  "Fungisida hanya dipertimbangkan setelah masalah hara diperiksa, mengikuti label dan saran petugas setempat."],
        sumber=["ppp_bs", "philrice_major", "irri_bs"]),
    "Tungro Virus": dict(
        nama="Tungro", latin="Penyebab: dua virus (RTBV dan RTSV), ditularkan wereng hijau (Nephotettix virescens)",
        ringkas="Daun muda belang, daun tua menguning hingga jingga, tanaman kerdil dan anakan berkurang.",
        gejala=["Perubahan warna daun dari kuning hingga kuning-jingga, dimulai dari ujung daun.",
                "Tanaman kerdil dengan jumlah anakan sedikit.",
                "Penyebaran bergantung pada populasi wereng hijau sebagai vektor."],
        tindakan=["Tanam serempak dengan petani sekitar dan beri masa bera supaya siklus wereng dan virus terputus.",
                  "Gunakan varietas tahan dan lakukan pergiliran varietas.",
                  "Jauhkan persemaian dari pertanaman terinfeksi; cabut dan benamkan tanaman atau singgang yang bergejala.",
                  "Hindari pupuk N berlebihan; pengendalian wereng sebaiknya mengikuti rekomendasi penyuluh."],
        sumber=["philrice_major", "tnau_tungro", "ppp_glh"]),
    "Healthy Leaf": dict(
        nama="Daun sehat", latin="Tidak tampak gejala dari tiga penyakit yang dipelajari",
        ringkas="Daun hijau merata tanpa bercak, garis kuning, atau perubahan warna yang mencolok.",
        gejala=["Warna hijau merata pada helai daun.", "Tidak ada bercak, garis kebasahan, atau belang kuning-jingga."],
        tindakan=["Tetap lakukan pemantauan rutin, terutama pada musim lembap.",
                  "Kategori ini hanya berarti tidak tampak gejala hawar daun bakteri, bercak cokelat, atau tungro pada foto; penyakit atau gangguan lain tidak dinilai model."],
        sumber=["irri_diseases"]),
}
