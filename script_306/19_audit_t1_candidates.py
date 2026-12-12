
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ADNI_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

MRI_FILE = ADNI_DIR / "757-ID_Subject_Cohort_Key_MRI_14Nov2026.csv"
DXSUM_FILE = ADNI_DIR / "757-ID_Subject_Cohort_DXSUM_14Nov2026.csv"

for file in [MRI_FILE, DXSUM_FILE]:
    if not file.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file}")

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

mri = pd.read_csv(MRI_FILE, low_memory=False)
dxsum = pd.read_csv(DXSUM_FILE, low_memory=False)

# Vérification des colonnes nécessaires
required_mri = {
    "subject_id",
    "series_type",
    "image_date",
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
# 3. BASELINE MCI
# ============================================================

baseline = dxsum[
    (
        dxsum["VISCODE2"].astype(str).str.strip().str.lower() == "bl"
    )
    & (
        pd.to_numeric(dxsum["DIAGNOSIS"], errors="coerce") == 2
    )
].copy()

baseline["EXAMDATE"] = pd.to_datetime(
    baseline["EXAMDATE"], errors="coerce"
)

baseline["PTID"] = baseline["PTID"].astype(str).str.strip()

baseline = (
    baseline.dropna(subset=["EXAMDATE"])
    [["PTID", "EXAMDATE"]]
    .drop_duplicates("PTID")
    .rename(columns={
        "PTID": "subject_id",
        "EXAMDATE": "baseline_date"
    })
)

# ============================================================
# 4. SERIES T1
# ============================================================

t1 = mri[
    mri["series_type"].astype(str).str.strip().str.lower() == "t1w"
].copy()

t1["image_date"] = pd.to_datetime(
    t1["image_date"], errors="coerce"
)

t1["subject_id"] = t1["subject_id"].astype(str).str.strip()

t1 = t1.dropna(subset=["image_date", "subject_id"])

# ============================================================
# 5. RAPPROCHEMENT AVEC BASELINE
# ============================================================

matched = t1.merge(
    baseline,
    on="subject_id",
    how="inner"
)

matched["days_before_baseline"] = (
    matched["baseline_date"] - matched["image_date"]
).dt.days

# Fenêtre de 90 jours, sans IRM postérieure
candidates = matched[
    matched["days_before_baseline"].between(0, 90)
].copy()

# ============================================================
# 6. NOMBRE DE SERIES ET D'IMAGES
# ============================================================

print("=" * 75)
print("1. NOMBRE DE SERIES ET D'IMAGES")
print("=" * 75)

print("Séries candidates :", len(candidates))
print("Participants :", candidates["subject_id"].nunique())

for col in ["image_id", "series_instance_uid", "study_instance_uid"]:
    if col in candidates.columns:
        print(f"{col} uniques :", candidates[col].nunique())

# ============================================================
# 7. PARTICIPANTS AVEC PLUSIEURS SERIES
# ============================================================

print("\n" + "=" * 75)
print("2. PARTICIPANTS AVEC PLUSIEURS SERIES")
print("=" * 75)

counts = candidates.groupby("subject_id").size()

print("Une seule série :", (counts == 1).sum())
print("Plusieurs séries :", (counts > 1).sum())

if not counts.empty:
    print("Maximum de séries pour un participant :", counts.max())
else:
    print("Aucune série candidate trouvée.")

print("\nParticipants avec le plus de séries :")
print(counts.sort_values(ascending=False).head(15))

# ============================================================
# 8. SERIES REPETEES LE MEME JOUR
# ============================================================

print("\n" + "=" * 75)
print("3. SERIES REPETEES LE MEME JOUR")
print("=" * 75)

same_day = (
    candidates.groupby(["subject_id", "image_date"])
    .size()
    .reset_index(name="number_of_series")
)

same_day = same_day[same_day["number_of_series"] > 1]

print("Groupes participant-date avec plusieurs séries :", len(same_day))
print(same_day.head(20).to_string(index=False))

# ============================================================
# 9. CARACTERISTIQUES TECHNIQUES
# ============================================================

print("\n" + "=" * 75)
print("4. CARACTERISTIQUES TECHNIQUES")
print("=" * 75)

for col in [
    "magnetic_field_strength",
    "acquisition_plane",
    "acquisition_type",
    "number_volumes",
    "slices_per_volume",
    "slice_thickness",
    "scanner_manufacturer",
    "scanner_model",
]:
    if col in candidates.columns:
        print(f"\n--- {col} ---")
        print(candidates[col].value_counts(dropna=False).head(15))

# ============================================================
# 10. DESCRIPTION DES SERIES
# ============================================================

print("\n" + "=" * 75)
print("5. DESCRIPTION DES SERIES")
print("=" * 75)

print(
    candidates["series_description"]
    .value_counts(dropna=False)
    .head(30)
)

# ============================================================
# 11. EXEMPLES DE SERIES POUR UN MEME PARTICIPANT
# ============================================================

print("\n" + "=" * 75)
print("6. EXEMPLES DE SERIES POUR UN MEME PARTICIPANT")
print("=" * 75)

example_ids = counts[counts > 1].head(3).index

columns = [
    "subject_id",
    "image_id",
    "image_date",
    "days_before_baseline",
    "image_visit",
    "series_description",
    "magnetic_field_strength",
    "number_volumes",
    "slices_per_volume",
    "slice_thickness",
    "series_instance_uid",
    "loni_image",
]

for participant in example_ids:

    print(f"\nParticipant : {participant}")

    subset = candidates[
        candidates["subject_id"] == participant
    ]

    print(
        subset[[c for c in columns if c in subset.columns]]
        .to_string(index=False)
    )

print("\nINSPECTION TERMINEE")
