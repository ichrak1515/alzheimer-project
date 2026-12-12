
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

SOURCE_FILE = (
    PROJECT_ROOT / "data" / "raw" / "adni_tables_11Dec2026"
    / "306-ID_Image_Cohort_PTDEMOG_11Dec2026.csv"
)

COHORT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "cohort_final_306.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(SOURCE_FILE)
cohort = pd.read_csv(COHORT_FILE)

print("=" * 70)
print("AUDIT COMPLET - MODALITE DEMOGRAPHIQUE")
print("=" * 70)

print("\n1. DIMENSIONS")
print("PTDEMOG :", df.shape)
print("Cohorte :", cohort.shape)

# ============================================================
# 3. STRUCTURE
# ============================================================

print("\n2. COLONNES")
print(df.columns.tolist())

print("\n3. TYPES DES VARIABLES")
print(df.dtypes.to_string())

# ============================================================
# 4. PATIENTS AND IDENTIFIERS
# ============================================================

print("\n4. IDENTIFIANTS")

print("PTID uniques :", df["PTID"].nunique())
print("PTID manquants :", df["PTID"].isna().sum())
print("RID uniques :", df["RID"].nunique())
print("Lignes avec PTID dupliqué :", df["PTID"].duplicated().sum())

demographic_ids = set(df["PTID"].dropna().astype(str).str.strip())
cohort_ids = set(cohort["PTID"].dropna().astype(str).str.strip())

print("Patients dans PTDEMOG :", len(demographic_ids))
print("Patients dans cohorte :", len(cohort_ids))
print("Patients communs :", len(demographic_ids & cohort_ids))
print("Absents de PTDEMOG :", len(cohort_ids - demographic_ids))
print("Absents de cohorte :", len(demographic_ids - cohort_ids))

# ============================================================
# 5. VISIT ANALYSIS
# ============================================================

print("\n5. REPARTITION DES VISITES")

print("\nVISCODE :")
print(df["VISCODE"].value_counts(dropna=False).to_string())

print("\nVISCODE2 :")
print(df["VISCODE2"].value_counts(dropna=False).to_string())

print("\nPHASE :")
print(df["PHASE"].value_counts(dropna=False).to_string())

print("\nPatients par code de visite :")
visit_patients = (
    df.groupby("VISCODE2", dropna=False)["PTID"]
    .nunique()
    .sort_values(ascending=False)
)
print(visit_patients.to_string())

# ============================================================
# 6. SCREENING ANALYSIS
# ============================================================

screening = df[df["VISCODE2"] == "sc"].copy()

print("\n6. AUDIT SCREENING (VISCODE2 = sc)")
print("Nombre de lignes :", len(screening))
print("Patients uniques :", screening["PTID"].nunique())
print("Doublons PTID :", screening["PTID"].duplicated().sum())

screening_duplicates = screening[
    screening["PTID"].duplicated(keep=False)
].sort_values(["PTID", "VISDATE"])

print("\nPatients avec plusieurs lignes screening :")
print(
    screening_duplicates[
        ["PTID", "PHASE", "VISCODE", "VISCODE2", "VISDATE"]
    ].to_string(index=False)
)

screening_duplicates.to_csv(
    OUTPUT_DIR / "screening_duplicates.csv",
    index=False,
)

# ============================================================
# 7. DEMOGRAPHIC VARIABLES
# ============================================================

FEATURES = [
    "PTGENDER",
    "PTEDUCAT",
    "PTMARRY",
    "PTETHCAT",
    "PTRACCAT",
    "PTHAND",
    "PTWORK",
    "PTWORKHS",
    "PTHOME",
    "PTTLANG",
    "PTPLANG",
]

available_features = [c for c in FEATURES if c in df.columns]

print("\n7. AUDIT DES VARIABLES DEMOGRAPHIQUES")

missing_all = []
distributions_all = []

for col in available_features:

    missing_all.append({
        "variable": col,
        "missing_count": df[col].isna().sum(),
        "missing_percent": df[col].isna().mean() * 100,
        "unique_values": df[col].nunique(dropna=True),
    })

    print(f"\n{col}")
    print("Valeurs manquantes :", df[col].isna().sum())
    print("Valeurs distinctes :", df[col].nunique(dropna=True))
    print(df[col].value_counts(dropna=False).to_string())

    for value, count in df[col].value_counts(dropna=False).items():
        distributions_all.append({
            "variable": col,
            "value": value,
            "count": count,
        })

pd.DataFrame(missing_all).to_csv(
    OUTPUT_DIR / "demographic_missing_values.csv",
    index=False,
)

pd.DataFrame(distributions_all).to_csv(
    OUTPUT_DIR / "demographic_distributions.csv",
    index=False,
)

# ============================================================
# 8. SCREENING MISSING VALUES
# ============================================================

print("\n8. VALEURS MANQUANTES - SCREENING")

screening_missing = screening[available_features].isna().sum()

print(screening_missing.to_string())

screening_missing_df = pd.DataFrame({
    "variable": screening_missing.index,
    "missing_count": screening_missing.values,
    "missing_percent": (
        screening_missing.values / len(screening) * 100
    ),
})

screening_missing_df.to_csv(
    OUTPUT_DIR / "screening_missing_values.csv",
    index=False,
)

# ============================================================
# 9. DATE ANALYSIS
# ============================================================

print("\n9. ANALYSE DES DATES")

df["VISDATE_PARSED"] = pd.to_datetime(
    df["VISDATE"], errors="coerce"
)

print("Dates manquantes :", df["VISDATE_PARSED"].isna().sum())
print("Date minimale :", df["VISDATE_PARSED"].min())
print("Date maximale :", df["VISDATE_PARSED"].max())

print("\nDates screening :")
print("Dates manquantes :", screening["VISDATE"].isna().sum())

# ============================================================
# 10. AGE AUDIT
# ============================================================

print("\n10. AUDIT AGE")

if "PTDOBYY" in screening.columns:

    reference = screening.copy()
    reference["VISDATE"] = pd.to_datetime(
        reference["VISDATE"], errors="coerce"
    )

    reference["PTDOBYY"] = pd.to_datetime(
        reference["PTDOBYY"], errors="coerce"
    )

    reference["AGE_APPROX"] = (
        reference["VISDATE"].dt.year
        - reference["PTDOBYY"].dt.year
    )

    print("Age calculé à partir de PTDOBYY :")
    print(reference["AGE_APPROX"].describe().to_string())

    print(
        "Âges inférieurs à 18 :",
        (reference["AGE_APPROX"] < 18).sum()
    )

    print(
        "Âges supérieurs à 110 :",
        (reference["AGE_APPROX"] > 110).sum()
    )

# ============================================================
# 11. DUPLICATE RECORDS
# ============================================================

print("\n11. DOUBLONS COMPLETS")

print("Lignes dupliquées :", df.duplicated().sum())

# ============================================================
# 12. SAVE AUDIT TABLES
# ============================================================

df.to_csv(
    OUTPUT_DIR / "demographic_source_with_parsed_dates.csv",
    index=False,
)

screening.to_csv(
    OUTPUT_DIR / "demographic_screening_all.csv",
    index=False,
)

print("\n" + "=" * 70)
print("AUDIT TERMINE")
print("=" * 70)
print("Résultats enregistrés dans :", OUTPUT_DIR)
