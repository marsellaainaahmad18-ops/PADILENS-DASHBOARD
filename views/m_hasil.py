from core.config import art
from core.data import csv
from core.theme import section_switch
from views import p3_eksplorasi, p4_statistika, p5_representasi, p6_evaluasi, p7_robustness


def _banner():
    try:
        g = csv("gallery.csv")
        return art(g[g.kelas == "Tungro Virus"].thumb.iloc[1])
    except Exception:  # noqa: BLE001
        return None


def render():
    section_switch(
        "sec_hasil",
        {"Data & kualitas foto": p3_eksplorasi.render, "Uji statistika": p4_statistika.render, "Kinerja model": p6_evaluasi.render,
         "Ketahanan & keraguan": p7_robustness.render, "Cara foto jadi angka": p5_representasi.render},
        ("", "Hasil penelitian", "Dari data mentah sampai model yang bisa dipercaya",
         "Pilih topik di bawah. Setiap topik menjelaskan tujuan, hasil, dan cara membacanya. Angka diambil langsung dari output notebook."),
        image=_banner(),
        icons={"Data & kualitas foto": ":material/photo_library:", "Uji statistika": ":material/functions:", "Kinerja model": ":material/leaderboard:",
               "Ketahanan & keraguan": ":material/shield:", "Cara foto jadi angka": ":material/hub:"})
