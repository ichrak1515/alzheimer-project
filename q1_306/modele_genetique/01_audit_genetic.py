
from pathlib import Path
import pandas as pd

# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables_11Dec2026"

APOE_FILE = DATA_DIR / "306-ID_Image_Cohort_APOERES_11Dec2026.csv"
COHORT_FILE = PROJECT_ROOT / "data" / "processed" / "cohort_final_306.csv"

OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

apoe = pd.read_csv(APOE_FILE)
cohort = pd.read_csv(COHORT_FILE)

print("=" * 70)
print("AUDIT DES DONNEES GENETIQUES APOE")
print("=" * 70)

# ============================================================
# 3. STRUCTURE
# ============================================================

print("\n1. STRUCTURE DU FICHIER APOERES")

print("Dimensions :", apoe.shape)
print("\nColonnes :")
print(apoe.columns.tolist())

print("\nTypes des colonnes :")
print(apoe.dtypes)

print("\nPremières lignes :")
print(apoe.head(10).to_string())

# ============================================================
# 4. IDENTIFIERS
# ============================================================

print("\n2. AUDIT DES IDENTIFIANTS")

if "PTID" not in apoe.columns:
    raise ValueError("La colonne PTID est absente du fichier APOERES.")

apoe["PTID"] = apoe["PTID"].astype("string").str.strip()
cohort["PTID"] = cohort["PTID"].astype("string").str.strip()

print("Lignes APOERES :", len(apoe))
print("PTID uniques :", apoe["PTID"].nunique())
print("PTID manquants :", apoe["PTID"].isna().sum())
print("Lignes avec PTID dupliqué :", apoe["PTID"].duplicated().sum())

cohort_ids = set(cohort["PTID"].dropna())
apoe_ids = set(apoe["PTID"].dropna())

common_ids = cohort_ids & apoe_ids
missing_ids = cohort_ids - apoe_ids
extra_ids = apoe_ids - cohort_ids

print("\nPatients dans la cohorte :", len(cohort_ids))
print("Patients APOERES :", len(apoe_ids))
print("Patients communs :", len(common_ids))
print("Patients sans données APOERES :", len(missing_ids))
print("Patients hors cohorte :", len(extra_ids))

pd.DataFrame({
    "PTID": sorted(missing_ids)
}).to_csv(OUTPUT_DIR / "apoe_missing_patients.csv", index=False)

pd.DataFrame({
    "PTID": sorted(extra_ids)
}).to_csv(OUTPUT_DIR / "apoe_extra_patients.csv", index=False)

# ============================================================
# 5. MISSING VALUES
# ============================================================

print("\n3. VALEURS MANQUANTES")

missing = pd.DataFrame({
    "missing_count": apoe.isna().sum(),
    "missing_percent": apoe.isna().mean() * 100,
})

print(missing.to_string())

missing.to_csv(OUTPUT_DIR / "apoe_missing_values.csv")

# ============================================================
# 6. COLUMN DISTRIBUTIONS
# ============================================================

print("\n4. DISTRIBUTIONS DES VARIABLES")

distribution_results = []

for col in apoe.columns:
    if col == "PTID":
        continue

    print(f"\n--- {col} ---")
    counts = apoe[col].value_counts(dropna=False)

    print(counts.to_string())

    for value, count in counts.items():
        distribution_results.append({
            "variable": col,
            "value": value,
            "count": count,
            "percentage": count / len(apoe) * 100,
        })

pd.DataFrame(distribution_results).to_csv(
    OUTPUT_DIR / "apoe_distributions.csv",
    index=False,
)

# ============================================================
# 7. DUPLICATE PATIENTS
# ============================================================

print("\n5. PATIENTS AVEC PLUSIEURS ENREGISTREMENTS")

duplicate_patients = apoe[
    apoe["PTID"].duplicated(keep=False)
].sort_values("PTID")

print("Nombre de lignes concernées :", len(duplicate_patients))
print("Nombre de patients concernés :",
      duplicate_patients["PTID"].nunique())

duplicate_patients.to_csv(
    OUTPUT_DIR / "apoe_duplicate_patients.csv",
    index=False,
)

if not duplicate_patients.empty:
    print("\nExemples :")
    print(duplicate_patients.head(20).to_string(index=False))

# ============================================================
# 8. DATE AND VISIT INFORMATION
# ============================================================

print("\n6. INFORMATIONS TEMPORELLES")

for col in apoe.columns:
    if "DATE" in col.upper():
        dates = pd.to_datetime(apoe[col], errors="coerce")

        print(f"\nColonne : {col}")
        print("Dates valides :", dates.notna().sum())
        print("Dates manquantes :", dates.isna().sum())
        print("Date minimale :", dates.min())
        print("Date maximale :", dates.max())

for col in ["VISCODE", "VISCODE2", "PHASE"]:
    if col in apoe.columns:
        print(f"\nDistribution {col} :")
        print(apoe[col].value_counts(dropna=False).to_string())

# ============================================================
# 9. SAVE SUMMARY
# ============================================================

summary = {
    "n_rows": len(apoe),
    "n_columns": len(apoe.columns),
    "n_unique_ptid": apoe["PTID"].nunique(),
    "missing_ptid": int(apoe["PTID"].isna().sum()),
    "duplicate_ptid_rows": int(apoe["PTID"].duplicated().sum()),
    "cohort_patients": len(cohort_ids),
    "common_patients": len(common_ids),
    "patients_without_apoe": len(missing_ids),
    "patients_outside_cohort": len(extra_ids),
    "missing_cells": int(apoe.isna().sum().sum()),
}

pd.DataFrame([summary]).to_csv(
    OUTPUT_DIR / "apoe_audit_summary.csv",
    index=False,
)

print("\n" + "=" * 70)
print("AUDIT APOE TERMINE")
print("=" * 70)
print(pd.Series(summary).to_string())
print("\nRésultats enregistrés dans :", OUTPUT_DIR)
