
from pathlib import Path

import pandas as pd


# ============================================================
# CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COHORT_PATH = PROJECT_ROOT / "data" / "processed" / "cohort_final_306.csv"

BIOMARKER_PATH = (
    PROJECT_ROOT
    / "data"
    / "raw"
    / "adni_tables_11Dec2026"
    / "306-ID_Image_Cohort_UPENNBIOMK_ROCHE_ELECSYS_11Dec2026.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

BIOMARKERS = ["ABETA40", "ABETA42", "TAU", "PTAU"]


# ============================================================
# CHARGEMENT
# ============================================================

print("=" * 70)
print("AUDIT DES BIOMARQUEURS ADNI")
print("=" * 70)

cohort = pd.read_csv(COHORT_PATH)
df = pd.read_csv(BIOMARKER_PATH, low_memory=False)

print("\n1. DIMENSIONS")
print("Cohorte de référence :", cohort.shape)
print("Table biomarqueurs :", df.shape)

# Vérification des colonnes nécessaires
required_cohort = ["PTID", "target"]
required_biomarkers = ["PTID", "VISCODE2"] + BIOMARKERS

for col in required_cohort:
    if col not in cohort.columns:
        raise ValueError(f"Colonne absente de la cohorte : {col}")

for col in required_biomarkers:
    if col not in df.columns:
        raise ValueError(f"Colonne absente des biomarqueurs : {col}")


# ============================================================
# 2. COUVERTURE DE LA COHORTE
# ============================================================

cohort_ids = set(cohort["PTID"].dropna().astype(str))
biomarker_ids = set(df["PTID"].dropna().astype(str))

print("\n2. COUVERTURE DES PATIENTS")
print("Patients dans la cohorte :", len(cohort_ids))
print("Patients dans la table :", len(biomarker_ids))
print("Patients communs :", len(cohort_ids & biomarker_ids))
print("Patients sans données dans cette table :", len(cohort_ids - biomarker_ids))
print("Patients hors cohorte :", len(biomarker_ids - cohort_ids))


# ============================================================
# 3. VISITES DISPONIBLES
# ============================================================

print("\n3. DISTRIBUTION DES VISITES (VISCODE2)")
print(df["VISCODE2"].value_counts(dropna=False).to_string())

baseline = df[
    df["PTID"].astype(str).isin(cohort_ids)
    & (df["VISCODE2"].astype(str).str.lower() == "bl")
].copy()

print("\n4. DONNEES BASELINE")
print("Nombre de lignes :", len(baseline))
print("Patients uniques :", baseline["PTID"].nunique())
print("Doublons PTID :", baseline["PTID"].duplicated().sum())


# ============================================================
# 5. DISPONIBILITE DES BIOMARQUEURS
# ============================================================

print("\n5. DISPONIBILITE DES BIOMARQUEURS - BASELINE")

for col in BIOMARKERS:
    baseline[col] = pd.to_numeric(baseline[col], errors="coerce")

    available = baseline[col].notna().sum()
    missing = baseline[col].isna().sum()

    print(f"\n{col}")
    print("Valeurs disponibles :", available)
    print("Valeurs manquantes :", missing)

    if available > 0:
        print("Moyenne :", baseline[col].mean())
        print("Écart-type :", baseline[col].std())
        print("Minimum :", baseline[col].min())
        print("Médiane :", baseline[col].median())
        print("Maximum :", baseline[col].max())


# ============================================================
# 6. REPARTITION PAR CLASSE
# ============================================================

print("\n6. DISPONIBILITE PAR CLASSE")

baseline_with_target = baseline.merge(
    cohort[["PTID", "target"]],
    on="PTID",
    how="left",
    validate="many_to_one"
)

for col in BIOMARKERS:
    print(f"\n{col}")
    print(
        baseline_with_target.groupby("target")[col]
        .agg(["count", "mean", "std", "median"])
        .to_string()
    )


# ============================================================
# 7. EXPORT DE L'AUDIT
# ============================================================

baseline.to_csv(
    OUTPUT_DIR / "biomarkers_baseline_audit.csv",
    index=False
)

print("\n" + "=" * 70)
print("AUDIT TERMINE")
print("=" * 70)
print("Fichier exporte :", OUTPUT_DIR / "biomarkers_baseline_audit.csv")
