
from pathlib import Path
import pandas as pd
import numpy as np

# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    Path(__file__).resolve().parent
    / "results"
    / "demographic_baseline_306.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results" / "audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

print("=" * 65)
print("AUDIT COMPLET DE LA BASELINE DEMOGRAPHIQUE")
print("=" * 65)

# ============================================================
# 2. STRUCTURE
# ============================================================

print("\n1. STRUCTURE")
print("Dimensions :", df.shape)
print("Colonnes :", df.columns.tolist())
print("\nTypes :")
print(df.dtypes)

print("\nPTID uniques :", df["PTID"].nunique())
print("PTID manquants :", df["PTID"].isna().sum())
print("Doublons PTID :", df["PTID"].duplicated().sum())

# ============================================================
# 3. MISSING VALUES
# ============================================================

print("\n2. VALEURS MANQUANTES")

missing = pd.DataFrame({
    "missing_count": df.isna().sum(),
    "missing_percent": df.isna().mean() * 100
})

print(missing.to_string())

missing.to_csv(OUTPUT_DIR / "demographic_missing_values.csv")

# ============================================================
# 4. AGE AUDIT
# ============================================================

print("\n3. AUDIT AGE")

df["AGE"] = pd.to_numeric(df["AGE"], errors="coerce")

print(df["AGE"].describe())

invalid_age = df[
    (df["AGE"].isna()) |
    (df["AGE"] < 18) |
    (df["AGE"] > 110)
]

print("\nÂges invalides :", len(invalid_age))

print("\nÂges inférieurs à 60 :", (df["AGE"] < 60).sum())
print("Âges supérieurs ou égaux à 85 :", (df["AGE"] >= 85).sum())

invalid_age.to_csv(
    OUTPUT_DIR / "demographic_invalid_age.csv",
    index=False
)

# ============================================================
# 5. CATEGORICAL VARIABLES
# ============================================================

categorical_vars = [
    "PTGENDER",
    "PTEDUCAT",
    "PTMARRY",
    "PTETHCAT",
    "PTRACCAT",
    "PTHAND",
    "PTHOME",
    "PTTLANG",
    "PTPLANG",
]

print("\n4. DISTRIBUTIONS CATEGORIELLES")

distribution_results = []

for col in categorical_vars:
    if col not in df.columns:
        continue

    print(f"\n--- {col} ---")

    counts = df[col].value_counts(dropna=False)

    for value, count in counts.items():
        percentage = count / len(df) * 100

        print(
            f"Valeur={value} | "
            f"Effectif={count} | "
            f"Pourcentage={percentage:.2f}%"
        )

        distribution_results.append({
            "variable": col,
            "value": value,
            "count": count,
            "percentage": percentage,
        })

distribution = pd.DataFrame(distribution_results)

distribution.to_csv(
    OUTPUT_DIR / "demographic_distributions.csv",
    index=False
)

# ============================================================
# 6. RARE CATEGORIES
# ============================================================

print("\n5. MODALITES RARES")

rare_results = []

for col in categorical_vars:
    if col not in df.columns:
        continue

    counts = df[col].value_counts(dropna=False)

    for value, count in counts.items():
        if count < 5:
            rare_results.append({
                "variable": col,
                "value": value,
                "count": count,
            })

rare = pd.DataFrame(rare_results)

print(rare.to_string(index=False) if not rare.empty else "Aucune")

rare.to_csv(
    OUTPUT_DIR / "demographic_rare_categories.csv",
    index=False
)

# ============================================================
# 7. NUMERIC OUTLIERS - AGE
# ============================================================

print("\n6. OUTLIERS AGE - METHODE IQR")

q1 = df["AGE"].quantile(0.25)
q3 = df["AGE"].quantile(0.75)
iqr = q3 - q1

lower = q1 - 1.5 * iqr
upper = q3 + 1.5 * iqr

age_outliers = df[
    (df["AGE"] < lower) |
    (df["AGE"] > upper)
].copy()

print("Q1 :", q1)
print("Q3 :", q3)
print("IQR :", iqr)
print("Limite inférieure :", lower)
print("Limite supérieure :", upper)
print("Nombre d'outliers :", len(age_outliers))

print(age_outliers[["PTID", "AGE"]].to_string(index=False))

age_outliers.to_csv(
    OUTPUT_DIR / "demographic_age_outliers.csv",
    index=False
)

# ============================================================
# 8. DATE AND PHASE AUDIT
# ============================================================

print("\n7. AUDIT DATES ET PHASES")

df["VISDATE"] = pd.to_datetime(df["VISDATE"], errors="coerce")

print("Dates manquantes :", df["VISDATE"].isna().sum())
print("Date minimale :", df["VISDATE"].min())
print("Date maximale :", df["VISDATE"].max())

print("\nDistribution des phases :")
print(df["PHASE"].value_counts(dropna=False))

# ============================================================
# 9. SAVE SUMMARY
# ============================================================

summary = {
    "n_patients": len(df),
    "n_unique_ptid": df["PTID"].nunique(),
    "duplicate_ptid": int(df["PTID"].duplicated().sum()),
    "missing_cells": int(df.isna().sum().sum()),
    "invalid_age": len(invalid_age),
    "age_outliers_iqr": len(age_outliers),
    "age_mean": df["AGE"].mean(),
    "age_median": df["AGE"].median(),
    "age_min": df["AGE"].min(),
    "age_max": df["AGE"].max(),
}

pd.DataFrame([summary]).to_csv(
    OUTPUT_DIR / "demographic_audit_summary.csv",
    index=False
)

print("\n" + "=" * 65)
print("AUDIT TERMINE")
print("=" * 65)
print("Résultats enregistrés dans :", OUTPUT_DIR)
print(pd.Series(summary).to_string())
