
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

# Vérification des colonnes nécessaires
required_mri = {
    "subject_id",
    "series_type",
    "image_date",
    "image_visit",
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
# 3. CONSTRUIRE LA LISTE DES DATES DE BASELINE MCI
# ============================================================

baseline = dxsum[
    (dxsum["VISCODE2"].astype(str).str.strip().str.lower() == "bl")
    & (pd.to_numeric(dxsum["DIAGNOSIS"], errors="coerce") == 2)
].copy()

baseline["EXAMDATE"] = pd.to_datetime(
    baseline["EXAMDATE"], errors="coerce"
)

baseline = baseline.dropna(subset=["EXAMDATE", "PTID"])

baseline = baseline[["PTID", "EXAMDATE"]].drop_duplicates("PTID")

baseline = baseline.rename(columns={
    "PTID": "subject_id",
    "EXAMDATE": "baseline_date"
})

baseline["subject_id"] = baseline["subject_id"].astype(str).str.strip()

# ============================================================
# 4. GARDER UNIQUEMENT LES SERIES IDENTIFIEES COMME T1w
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
# 5. ASSOCIER LES IRM AUX DATES DE BASELINE
# ============================================================

matched = t1.merge(
    baseline,
    on="subject_id",
    how="inner"
)

matched["difference_days"] = (
    matched["image_date"] - matched["baseline_date"]
).dt.days

matched["absolute_difference_days"] = (
    matched["difference_days"].abs()
)

# ============================================================
# 6. RAPPEL DES EFFECTIFS
# ============================================================

print("=" * 75)
print("1. RAPPEL DES EFFECTIFS")
print("=" * 75)

print("Participants avec baseline :", baseline["subject_id"].nunique())
print("Séries T1w :", len(t1))
print(
    "Participants avec au moins une série T1w :",
    t1["subject_id"].nunique()
)

print("\n" + "=" * 75)
print("2. IRM T1 DANS DIFFERENTES FENETRES AUTOUR DU BASELINE")
print("=" * 75)

for days in [30, 90, 180, 365]:

    selected = matched[
        matched["absolute_difference_days"] <= days
    ]

    print(
        f"Dans les +/- {days} jours : "
        f"{selected['subject_id'].nunique()} participants, "
        f"{len(selected)} séries"
    )

# ============================================================
# 7. VISITES DES IRM LES PLUS PROCHES DU BASELINE
# ============================================================

print("\n" + "=" * 75)
print("3. VISITES DES IRM LES PLUS PROCHES DU BASELINE")
print("=" * 75)

# Une seule série T1 la plus proche par participant
closest = (
    matched.sort_values("absolute_difference_days")
    .drop_duplicates("subject_id")
    .copy()
)

print("\nRépartition des codes de visite :")
print(closest["image_visit"].value_counts(dropna=False))

# ============================================================
# 8. DISTANCE ENTRE IRM ET BASELINE
# ============================================================

print("\n" + "=" * 75)
print("4. DISTANCE ENTRE IRM ET BASELINE")
print("=" * 75)

print(closest["absolute_difference_days"].describe())

print("\nExemples des 20 IRM les plus proches :")

columns = [
    "subject_id",
    "baseline_date",
    "image_date",
    "image_visit",
    "difference_days",
    "absolute_difference_days",
    "series_description",
    "magnetic_field_strength",
]

print(
    closest[
        [c for c in columns if c in closest.columns]
    ].head(20).to_string(index=False)
)

# ============================================================
# 9. PARTICIPANTS SANS IRM T1 IDENTIFIEE
# ============================================================

print("\n" + "=" * 75)
print("5. PARTICIPANTS SANS IRM T1 IDENTIFIEE")
print("=" * 75)

participants_with_t1 = set(t1["subject_id"].dropna().astype(str))
all_participants = set(baseline["subject_id"].dropna().astype(str))

without_t1 = all_participants - participants_with_t1

print("Participants sans aucune série T1 :", len(without_t1))
print("Exemples :", sorted(without_t1)[:20])

print("\nINSPECTION TERMINEE")
