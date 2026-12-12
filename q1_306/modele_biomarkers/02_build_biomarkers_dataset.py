
from pathlib import Path
import pandas as pd

# ============================================================
# CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COHORT_PATH = PROJECT_ROOT / "data" / "processed" / "cohort_final_306.csv"

AUDIT_PATH = (
    Path(__file__).resolve().parent
    / "results"
    / "audit"
    / "biomarkers_baseline_audit.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_PATH = OUTPUT_DIR / "biomarkers_dataset_306.csv"

FEATURES = ["ABETA42", "TAU", "PTAU"]


# ============================================================
# CHARGEMENT
# ============================================================

print("=" * 65)
print("CONSTRUCTION DU DATASET BIOLOGIQUE")
print("=" * 65)

cohort = pd.read_csv(COHORT_PATH)
baseline = pd.read_csv(AUDIT_PATH)

# ============================================================
# VERIFICATIONS
# ============================================================

if cohort["PTID"].duplicated().any():
    raise ValueError("Doublons PTID dans la cohorte.")

if baseline["PTID"].duplicated().any():
    raise ValueError("Doublons PTID dans les données biologiques.")

for col in ["PTID", "target"]:
    if col not in cohort.columns:
        raise ValueError(f"Colonne absente de la cohorte : {col}")

for col in ["PTID"] + FEATURES:
    if col not in baseline.columns:
        raise ValueError(f"Colonne absente des biomarqueurs : {col}")

# ============================================================
# SELECTION DES VARIABLES
# ============================================================

biomarkers = baseline[["PTID"] + FEATURES].copy()

for col in FEATURES:
    biomarkers[col] = pd.to_numeric(
        biomarkers[col], errors="coerce"
    )

# ============================================================
# FUSION AVEC LA COHORTE
# ============================================================

dataset = cohort[["PTID", "target"]].merge(
    biomarkers,
    on="PTID",
    how="left",
    validate="one_to_one"
)

# ============================================================
# CONTROLES
# ============================================================

print("\n1. DIMENSIONS")
print("Dataset :", dataset.shape)

print("\n2. REPARTITION DES CLASSES")
print(dataset["target"].value_counts().sort_index())

print("\n3. VALEURS MANQUANTES")
print(dataset.isna().sum())

print("\n4. STATISTIQUES DES BIOMARQUEURS")
print(dataset[FEATURES].describe().round(2))

print("\n5. CONTROLES DES IDENTIFIANTS")
print("PTID uniques :", dataset["PTID"].nunique())
print("Doublons :", dataset["PTID"].duplicated().sum())

# Vérification des données exploitables
if len(dataset) != 306:
    raise ValueError("Le dataset ne contient pas 306 patients.")

if dataset["PTID"].nunique() != 306:
    raise ValueError("Les PTID ne sont pas tous uniques.")

if dataset[FEATURES].isna().any().any():
    raise ValueError("Des valeurs manquantes persistent.")

if (dataset[FEATURES] <= 0).any().any():
    raise ValueError("Des valeurs nulles ou négatives sont présentes.")

# ============================================================
# EXPORT
# ============================================================

dataset.to_csv(OUTPUT_PATH, index=False)

print("\n" + "=" * 65)
print("CONSTRUCTION TERMINEE")
print("=" * 65)
print("Fichier :", OUTPUT_PATH)
print("Nombre de patients :", len(dataset))
print("Nombre de biomarqueurs :", len(FEATURES))
