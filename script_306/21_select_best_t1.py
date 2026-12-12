
import pandas as pd
from pathlib import Path

# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

MRI_FILE = DATA_DIR / "757-ID_Subject_Cohort_Key_MRI_14Nov2026.csv"
DX_FILE = DATA_DIR / "757-ID_Subject_Cohort_DXSUM_14Nov2026.csv"

for file in [MRI_FILE, DX_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file}")

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

mri = pd.read_csv(MRI_FILE, low_memory=False)
dx = pd.read_csv(DX_FILE, low_memory=False)

# Vérification des colonnes nécessaires
required_dx = {"PTID", "EXAMDATE", "VISCODE2", "DIAGNOSIS"}
required_mri = {
    "subject_id", "image_date", "series_type",
    "series_description", "magnetic_field_strength",
    "acquisition_type", "image_id"
}

missing_dx = required_dx - set(dx.columns)
missing_mri = required_mri - set(mri.columns)

if missing_dx:
    raise ValueError(f"Colonnes manquantes dans DXSUM : {missing_dx}")

if missing_mri:
    raise ValueError(f"Colonnes manquantes dans MRI : {missing_mri}")

# ============================================================
# 3. CONSTRUIRE LES DATES DE BASELINE MCI
# ============================================================

dx["EXAMDATE"] = pd.to_datetime(
    dx["EXAMDATE"], errors="coerce"
)

dx["VISCODE2"] = (
    dx["VISCODE2"].astype(str).str.strip().str.lower()
)

dx["DIAGNOSIS"] = pd.to_numeric(
    dx["DIAGNOSIS"], errors="coerce"
)

baseline = dx[
    (dx["VISCODE2"] == "bl") &
    (dx["DIAGNOSIS"] == 2)
][["PTID", "EXAMDATE"]].dropna()

baseline = baseline.drop_duplicates("PTID")

baseline = baseline.rename(columns={
    "PTID": "subject_id",
    "EXAMDATE": "baseline_date"
})

baseline["subject_id"] = (
    baseline["subject_id"].astype(str).str.strip()
)

# ============================================================
# 4. GARDER LES SERIES T1
# ============================================================

mri["subject_id"] = (
    mri["subject_id"].astype(str).str.strip()
)

mri["image_date"] = pd.to_datetime(
    mri["image_date"], errors="coerce"
)

mri_t1 = mri[
    mri["series_type"]
    .astype(str)
    .str.strip()
    .str.lower() == "t1w"
].copy()

# ============================================================
# 5. ASSOCIER CHAQUE IRM A LA BASELINE
# ============================================================

candidates = mri_t1.merge(
    baseline,
    on="subject_id",
    how="inner"
)

candidates["days_before_baseline"] = (
    candidates["baseline_date"] - candidates["image_date"]
).dt.days

# ============================================================
# 6. GARDER LES IRM DES 90 JOURS AVANT LA BASELINE
# ============================================================

candidates = candidates[
    candidates["days_before_baseline"].between(0, 90)
].copy()

if candidates.empty:
    raise ValueError(
        "Aucune série T1w trouvée dans les 90 jours précédant la baseline."
    )

# ============================================================
# 7. DEFINIR LES CRITERES DE SELECTION
# ============================================================

description = (
    candidates["series_description"]
    .fillna("")
    .astype(str)
    .str.upper()
)

candidates["is_repeat"] = description.str.contains(
    "REPEAT", regex=False
).astype(int)

candidates["field_priority"] = (
    candidates["magnetic_field_strength"] != 3.0
).astype(int)

candidates["is_3d"] = (
    candidates["acquisition_type"]
    .astype(str)
    .str.upper() == "3D"
).astype(int)

# ============================================================
# 8. TRIER LES SERIES
# ============================================================

candidates = candidates.sort_values(
    by=[
        "subject_id",
        "days_before_baseline",
        "is_repeat",
        "field_priority",
        "is_3d",
        "image_id"
    ],
    ascending=[True, True, True, True, False, True]
)

# ============================================================
# 9. SELECTIONNER UNE SERIE PAR PARTICIPANT
# ============================================================

selected = candidates.drop_duplicates(
    subset="subject_id",
    keep="first"
).copy()

# ============================================================
# 10. AJOUTER UNE JUSTIFICATION
# ============================================================

selected["selection_rule"] = (
    "90 jours maximum ; proximité du baseline ; "
    "non-REPEAT prioritaire ; 3T prioritaire à date égale"
)

# ============================================================
# 11. EXPORTER LES RESULTATS
# ============================================================

output_file = OUTPUT_DIR / "mri_t1_selected_90days_candidates.csv"

audit_file = OUTPUT_DIR / "mri_t1_90days_candidates_audit.csv"

selected.to_csv(output_file, index=False)
candidates.to_csv(audit_file, index=False)

# ============================================================
# 12. RESUME
# ============================================================

print("=" * 75)
print("SELECTION DES IRM T1")
print("=" * 75)

print(
    "Participants avec une série sélectionnée :",
    selected["subject_id"].nunique()
)

print("Nombre de séries sélectionnées :", len(selected))
print("Nombre de séries candidates :", len(candidates))

print("\nRépartition du champ magnétique :")
print(selected["magnetic_field_strength"].value_counts(dropna=False))

print("\nRépartition des descriptions :")
print(selected["series_description"].value_counts().head(15))

print("\nÉcart entre IRM et baseline :")
print(selected["days_before_baseline"].describe())

print("\nFichiers enregistrés :")
print(output_file)
print(audit_file)

print("\nSELECTION TERMINEE")
