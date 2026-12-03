"""Konstanta proyek: lokasi berkas, palet warna, label kelas dan model."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ART_DIR = os.path.join(ROOT, "artifacts")
# Bila folder artifacts/ tidak ada (mis. berkasnya terunggah ke akar repo), pakai akar repo.
if not os.path.isfile(os.path.join(_ART_DIR, "meta.json")) and os.path.isfile(os.path.join(ROOT, "meta.json")):
    _ART_DIR = ROOT
ART = os.environ.get("PADILENS_ARTIFACTS", _ART_DIR)
ASSETS = os.path.join(ROOT, "assets")

APP_NAME = "PadiLens"
TAGLINE = "Beyond the Leaf, Beyond the Prediction."
SUBTITLE = "Rice Leaf Disease Detection, Statistical Analysis, and Predictive Insights."

# Palet utama
DEEP_FOREST = "#203D32"
RICE_GREEN = "#52785B"
SAGE = "#A8B9A0"
GOLD = "#D5B568"
IVORY = "#F5F6F0"
WHITE = "#FFFFFF"
CHARCOAL = "#26332D"
MUTED = "#5E6B63"
LINE = "#DCE2D8"

# Kelas: kunci sesuai nama folder data (urutan = urutan kelas model, alfabetis)
CLASSES = ["Bacterial Leaf Blight", "Brown Spot", "Healthy Leaf", "Tungro Virus"]
CLASS_ID = {"Bacterial Leaf Blight": "Hawar daun bakteri", "Brown Spot": "Bercak cokelat",
            "Healthy Leaf": "Daun sehat", "Tungro Virus": "Tungro"}
CLASS_COLOR = {"Healthy Leaf": "#52785B", "Brown Spot": "#956544",
               "Bacterial Leaf Blight": "#B8A34C", "Tungro Virus": "#C77C40"}
CLASS_SHORT = {"Bacterial Leaf Blight": "BLB", "Brown Spot": "BS", "Healthy Leaf": "HL", "Tungro Virus": "TV"}

# Model: kode sesuai notebook (Langkah 8)
MODEL_NAMES = {"B0": "B0 Metadata", "M1": "M1 Handcrafted", "M2": "M2 DINOv2 global", "M3": "M3 DINOv3 global",
               "M4": "M4 DINOv3 global+local", "M5": "M5 Fusion", "M6": "M6 YOLO26 global"}
MODEL_LABEL = {"B0": "Baseline metadata", "M1": "Warna + tekstur", "M2": "DINOv2 global", "M3": "DINOv3 global",
               "M4": "DINOv3 global + lokal", "M5": "Fusi M1 + M4", "M6": "YOLO26 global"}
MODEL_DIM = {"B0": 3, "M1": 68, "M2": 384, "M3": 384, "M4": 1152, "M5": 1220, "M6": 1280}
SET_ID = {"development": "Pengembangan", "calibration": "Kalibrasi", "test": "Uji"}

# Berkas artefak yang dibaca dashboard (dihasilkan Langkah 13 notebook)
REQUIRED_ANALYSIS = ["meta.json", "image_index.csv", "raw_audit.csv", "features_handcrafted.csv", "table_kruskal_wallis.csv",
                     "dunn_holm_all.csv", "permanova.json", "pca_scores.csv", "pca_variance.csv", "pca_loadings.csv",
                     "cv_folds.csv", "test_summary.csv", "test_predictions.csv", "table_contrasts_test.csv",
                     "table_robustness.csv", "robustness_predictions.csv", "calibration_probabilities.csv",
                     "table_conformal.csv", "table_conformal_per_class.csv", "gallery.csv"]
REQUIRED_MODEL = ["meta.json", "model_portable.npz", "calibration_probabilities.csv"]


def art(*p):
    return os.path.join(ART, *p)


# Diisi app.py: objek halaman untuk tombol navigasi antarhalaman
PAGES_REG = {}
