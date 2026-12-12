
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "cohort_RID_list.csv"
OUTPUT_FILE = DATA_DIR / "cohort_RID_ARC.txt"

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {INPUT_FILE}")

# ============================================================
# 2. CHARGEMENT DES IDENTIFIANTS
# ============================================================

df = pd.read_csv(INPUT_FILE)

if "RID" not in df.columns:
    raise ValueError("La colonne RID est absente du fichier.")

# ============================================================
# 3. NETTOYAGE ET TRI DES RID
# ============================================================

ids = (
    pd.to_numeric(df["RID"], errors="coerce")
    .dropna()
    .astype(int)
    .drop_duplicates()
    .sort_values()
)

# ============================================================
# 4. EXPORT AU FORMAT ARC
# ============================================================

OUTPUT_FILE.write_text(
    ",".join(ids.astype(str)),
    encoding="utf-8"
)

# ============================================================
# 5. AFFICHAGE DU RESUME
# ============================================================

print("=" * 60)
print("EXPORT DES RID AU FORMAT ARC")
print("=" * 60)

print("Nombre de RID :", len(ids))
print("Fichier créé :", OUTPUT_FILE)

print("\nExtrait :")
print(",".join(ids.astype(str).head(15)))
