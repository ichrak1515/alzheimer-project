
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CHEMINS ET CHARGEMENT
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

FILE = DATA_DIR / "Fully_Processed_FDG_PET_DXSUM_14Nov2026.csv"

if not FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {FILE}")

df = pd.read_csv(FILE, low_memory=False)

df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")

for col in ["DIAGNOSIS", "DXAD", "DXDDUE"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# ============================================================
# 2. COHORTE MCI A LA BASELINE
# ============================================================

baseline = df[
    (df["VISCODE2"].astype(str).str.lower() == "bl")
    & (df["DIAGNOSIS"] == 2)
].copy()

baseline = baseline.drop_duplicates(subset="RID")

baseline = baseline[["RID", "PHASE", "EXAMDATE"]].rename(
    columns={
        "PHASE": "BASELINE_PHASE",
        "EXAMDATE": "BASELINE_DATE"
    }
)

print("=" * 75)
print("1. PARTICIPANTS SANS DATE DE BASELINE")
print("=" * 75)

missing = baseline[baseline["BASELINE_DATE"].isna()]
print(missing.to_string(index=False))

# On ne peut pas calculer le délai pour ces participants.
baseline_valid = baseline.dropna(subset=["BASELINE_DATE"]).copy()

# ============================================================
# 3. RATTACHER LES VISITES A LA BASELINE
# ============================================================

visits = df.merge(
    baseline_valid,
    on="RID",
    how="inner"
)

visits = visits.dropna(subset=["EXAMDATE"]).copy()

visits["ELAPSED_MONTHS"] = (
    (visits["EXAMDATE"] - visits["BASELINE_DATE"]).dt.days
    / 30.4375
)

# Exclure les visites antérieures à la baseline.
visits = visits[visits["ELAPSED_MONTHS"] >= 0].copy()

# ============================================================
# 4. IDENTIFIER LES CONVERSIONS ALZHEIMER CONFIRMEES
# ============================================================

# ADNI1 : DXAD = 1
# Autres phases : DIAGNOSIS = 3 et DXDDUE = 1

adni1_conversion = (
    (visits["PHASE"] == "ADNI1")
    & (visits["DIAGNOSIS"] == 3)
    & (visits["DXAD"] == 1)
)

other_phase_conversion = (
    (visits["PHASE"].isin(["ADNIGO", "ADNI2", "ADNI3", "ADNI4"]))
    & (visits["DIAGNOSIS"] == 3)
    & (visits["DXDDUE"] == 1)
)

visits["CONFIRMED_AD_CONVERSION"] = (
    adni1_conversion | other_phase_conversion
)

conversions = visits[
    visits["CONFIRMED_AD_CONVERSION"]
].copy()

first_conversion = (
    conversions.sort_values("EXAMDATE")
    .groupby("RID")
    .first()
    .reset_index()
)

print("\n" + "=" * 75)
print("2. CONVERSIONS ALZHEIMER CONFIRMEES")
print("=" * 75)

print("Nombre de visites de conversion :", len(conversions))
print("Participants avec conversion confirmée :",
      first_conversion["RID"].nunique())

print("\nRépartition par phase de la première conversion :")
print(first_conversion["PHASE"].value_counts(dropna=False))

# ============================================================
# 5. IDENTIFIER LES DEMENCES D'AUTRE CAUSE
# ============================================================

other_dementia = visits[
    (visits["DIAGNOSIS"] == 3)
    & (visits["DXDDUE"] == 2)
].copy()

first_other_dementia = (
    other_dementia.sort_values("EXAMDATE")
    .groupby("RID")
    .first()
    .reset_index()
)

print("\n" + "=" * 75)
print("3. DEMENCES D'AUTRE CAUSE")
print("=" * 75)

print("Nombre de visites :", len(other_dementia))
print("Participants concernés :",
      first_other_dementia["RID"].nunique())

# ============================================================
# 6. DELAIS DES PREMIERES CONVERSIONS
# ============================================================

print("\n" + "=" * 75)
print("4. DELAI DE LA PREMIERE CONVERSION")
print("=" * 75)

for horizon in [24, 36, 48]:

    count = (
        first_conversion["ELAPSED_MONTHS"] <= horizon
    ).sum()

    print(
        f"Conversions confirmées avant ou à {horizon} mois : "
        f"{count}"
    )

print("\nStatistiques des délais de conversion :")
print(first_conversion["ELAPSED_MONTHS"].describe())

# ============================================================
# 7. AFFICHER LES PREMIERES CONVERSIONS
# ============================================================

print("\n" + "=" * 75)
print("5. DETAILS DES PREMIERES CONVERSIONS")
print("=" * 75)

columns = [
    "RID",
    "BASELINE_PHASE",
    "PHASE",
    "EXAMDATE",
    "ELAPSED_MONTHS",
    "DIAGNOSIS",
    "DXDDUE",
    "DXAD"
]

print(
    first_conversion[columns]
    .sort_values("ELAPSED_MONTHS")
    .to_string(index=False)
)

# ============================================================
# 8. EXPORT
# ============================================================

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

first_conversion[columns].to_csv(
    OUTPUT_DIR / "confirmed_ad_conversions.csv",
    index=False
)

first_other_dementia[columns].to_csv(
    OUTPUT_DIR / "other_dementia_events.csv",
    index=False
)

print("\n" + "=" * 75)
print("ANALYSE TERMINEE")
print("=" * 75)
print("Fichiers exportés dans :", OUTPUT_DIR)
