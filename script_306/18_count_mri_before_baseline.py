
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

ADNI_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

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
    "image_visit",
    "magnetic_field_strength",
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
# 3. DATES DE BASELINE DES PARTICIPANTS MCI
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
# 4. SERIES T1 UNIQUEMENT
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
# 5. ASSOCIATION AVEC LES DATES DE BASELINE
# ============================================================

matched = t1.merge(
    baseline,
    on="subject_id",
    how="inner"
)

# Nombre de jours entre l'IRM et le baseline
matched["days_before_baseline"] = (
    matched["baseline_date"] - matched["image_date"]
).dt.days

# Exclure toutes les IRM postérieures au baseline
prior = matched[
    matched["days_before_baseline"] >= 0
].copy()

# ============================================================
# 6. IRM T1 AVANT OU AU JOUR DU BASELINE
# ============================================================

print("=" * 75)
print("1. IRM T1 AVANT OU AU JOUR DU BASELINE")
print("=" * 75)

for days in [30, 90, 180, 365]:

    selected = prior[
        prior["days_before_baseline"] <= days
    ]

    print(
        f"Dans les {days} jours précédant le baseline : "
        f"{selected['subject_id'].nunique()} participants, "
        f"{len(selected)} séries"
    )

# ============================================================
# 7. SELECTION DE LA SERIE T1 LA PLUS PROCHE
# ============================================================

print("\n" + "=" * 75)
print("2. SELECTION DE LA SERIE T1 LA PLUS PROCHE")
print("=" * 75)

for days in [90, 180]:

    candidates = prior[
        prior["days_before_baseline"] <= days
    ].copy()

    closest = (
        candidates.sort_values("days_before_baseline")
        .drop_duplicates("subject_id")
    )

    print(f"\nFenêtre : {days} jours")
    print("Participants :", closest["subject_id"].nunique())

    print("\nRépartition des visites :")
    print(closest["image_visit"].value_counts(dropna=False))

    print("\nRépartition des champs magnétiques :")
    print(
        closest["magnetic_field_strength"]
        .value_counts(dropna=False)
    )

    print("\nRépartition des descriptions :")
    print(closest["series_description"].value_counts().head(15))

    # Sauvegarder le tableau de contrôle
    output = OUTPUT_DIR / f"mri_t1_candidates_{days}days.csv"

    closest.to_csv(output, index=False)

    print("\nFichier sauvegardé :", output)

# ============================================================
# 8. PARTICIPANTS SANS IRM T1 AVANT LE BASELINE
# ============================================================

print("\n" + "=" * 75)
print("3. PARTICIPANTS SANS IRM T1 AVANT LE BASELINE")
print("=" * 75)

all_ids = set(baseline["subject_id"].astype(str))

for days in [90, 180]:

    selected = prior[
        prior["days_before_baseline"] <= days
    ]

    available = set(selected["subject_id"].astype(str))
    missing = all_ids - available

    print(f"\nFenêtre de {days} jours :")
    print("Sans IRM :", len(missing))
    print("Exemples :", sorted(missing)[:15])

print("\nINSPECTION TERMINEE")
