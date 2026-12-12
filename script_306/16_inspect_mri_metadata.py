
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

MRI_FILE = DATA_DIR / "757-ID_Subject_Cohort_Key_MRI_14Nov2026.csv"
DXSUM_FILE = DATA_DIR / "757-ID_Subject_Cohort_DXSUM_14Nov2026.csv"

for file in [MRI_FILE, DXSUM_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file}")

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

mri = pd.read_csv(MRI_FILE, low_memory=False)
dxsum = pd.read_csv(DXSUM_FILE, low_memory=False)

# Vérifier les colonnes nécessaires
required_mri = {
    "subject_id",
    "image_visit",
    "series_type",
    "series_description",
}

required_dxsum = {
    "PTID",
    "VISCODE2",
    "DIAGNOSIS",
    "EXAMDATE",
}

missing_mri = required_mri - set(mri.columns)
missing_dxsum = required_dxsum - set(dxsum.columns)

if missing_mri:
    raise ValueError(f"Colonnes manquantes dans MRI : {missing_mri}")

if missing_dxsum:
    raise ValueError(f"Colonnes manquantes dans DXSUM : {missing_dxsum}")

# ============================================================
# 3. STRUCTURE DES METADONNEES IRM
# ============================================================

print("=" * 75)
print("1. STRUCTURE DES METADONNEES IRM")
print("=" * 75)

print("Nombre d'examens :", len(mri))
print("Colonnes :", mri.columns.tolist())

print("\nExemples d'identifiants :")
print(mri["subject_id"].dropna().head(10).to_list())

print("\nNombre de participants uniques :",
      mri["subject_id"].nunique())

# ============================================================
# 4. TYPES D'IMAGES DISPONIBLES
# ============================================================

print("\n" + "=" * 75)
print("2. TYPES D'IMAGES DISPONIBLES")
print("=" * 75)

for col in ["series_type", "series_description"]:
    print(f"\n--- {col} ---")
    print(mri[col].value_counts(dropna=False).head(30))

# ============================================================
# 5. VISITES DES EXAMENS IRM
# ============================================================

print("\n" + "=" * 75)
print("3. VISITES DES EXAMENS IRM")
print("=" * 75)

print(mri["image_visit"].value_counts(dropna=False).head(30))

# ============================================================
# 6. RECHERCHE DES SERIES T1
# ============================================================

print("\n" + "=" * 75)
print("4. RECHERCHE DES SERIES T1")
print("=" * 75)

t1 = mri[
    mri["series_type"].astype(str).str.contains(
        "T1", case=False, na=False
    )
    |
    mri["series_description"].astype(str).str.contains(
        "T1", case=False, na=False
    )
].copy()

print("Nombre de séries potentiellement T1 :", len(t1))
print("Participants uniques :", t1["subject_id"].nunique())

print("\nRépartition des visites T1 :")
print(t1["image_visit"].value_counts(dropna=False).head(30))

print("\nExemples de séries T1 :")

cols = [
    "subject_id",
    "image_visit",
    "image_date",
    "series_type",
    "series_description",
    "magnetic_field_strength",
]

print(
    t1[[c for c in cols if c in t1.columns]]
    .head(20)
    .to_string(index=False)
)

# ============================================================
# 7. COMPARAISON AVEC LES IDENTIFIANTS DE LA COHORTE
# ============================================================

print("\n" + "=" * 75)
print("5. COMPARAISON AVEC LES IDENTIFIANTS DE LA COHORTE")
print("=" * 75)

baseline = dxsum[
    (dxsum["VISCODE2"] == "bl")
    & (dxsum["DIAGNOSIS"] == 2)
].copy()

baseline["EXAMDATE"] = pd.to_datetime(
    baseline["EXAMDATE"], errors="coerce"
)

cohort_ptids = set(
    baseline["PTID"].dropna().astype(str).str.strip()
)

mri_subjects = set(
    mri["subject_id"].dropna().astype(str).str.strip()
)

print("Participants MCI au baseline :", len(cohort_ptids))
print("Identifiants IRM :", len(mri_subjects))

print(
    "Correspondances PTID / subject_id :",
    len(cohort_ptids.intersection(mri_subjects))
)

print("\nExemples PTID de la cohorte :")
print(list(cohort_ptids)[:10])

print("\nExemples subject_id IRM :")
print(list(mri_subjects)[:10])

# ============================================================
# 8. SERIES T1 ET VISITES BASELINE
# ============================================================

print("\n" + "=" * 75)
print("6. SERIES T1 ET VISITES BASELINE")
print("=" * 75)

baseline_visits = t1[
    t1["image_visit"].astype(str).str.lower().isin(
        ["bl", "baseline"]
    )
]

print("Séries T1 au baseline :", len(baseline_visits))

print(
    "Participants uniques avec T1 au baseline :",
    baseline_visits["subject_id"].nunique()
)

# ============================================================
# 9. FIN
# ============================================================

print("\nINSPECTION TERMINEE")
