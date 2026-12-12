
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
DATA_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "cohort_labels_24_36_48_months.csv"

OUTPUT_CSV = DATA_DIR / "cohort_RID_list.csv"
OUTPUT_TXT = DATA_DIR / "cohort_RID_list.txt"

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {INPUT_FILE}")

# ============================================================
# 2. CHARGEMENT DE LA COHORTE
# ============================================================

df = pd.read_csv(INPUT_FILE)

# Vérifier les identifiants
if "RID" not in df.columns:
    raise ValueError("La colonne RID est absente du fichier.")

# ============================================================
# 3. EXTRACTION DES RID UNIQUES
# ============================================================

ids = (
    df[["RID"]]
    .dropna()
    .drop_duplicates()
    .sort_values("RID")
    .copy()
)

# Vérifier que les RID sont numériques
ids["RID"] = pd.to_numeric(ids["RID"], errors="raise")

# ============================================================
# 4. EXPORT CSV ET TXT
# ============================================================

ids.to_csv(OUTPUT_CSV, index=False)

ids["RID"].astype(int).to_csv(
    OUTPUT_TXT,
    index=False,
    header=False
)

# ============================================================
# 5. AFFICHAGE DU RESUME
# ============================================================

print("=" * 60)
print("EXPORT DES IDENTIFIANTS")
print("=" * 60)

print("Participants dans la cohorte :", len(df))
print("RID uniques :", ids["RID"].nunique())
print("RID manquants :", df["RID"].isna().sum())

print("\nExemple de RID :")
print(ids.head(10))

print("\nFichiers créés :")
print(OUTPUT_CSV)
print(OUTPUT_TXT)
