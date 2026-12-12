
from pathlib import Path
import pandas as pd
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_FILE = (
    PROJECT_ROOT
    / "outputs"
    / "cognitive_audit"
    / "cognitive_baseline_306.csv"
)

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cognitive_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

SCORES = [
    "ADAS_TOTSCORE",
    "ADAS_TOTAL13",
    "CDR_CDGLOBAL",
    "CDR_CDRSB",
    "MMSE_MMSCORE",
    "MOCA_MOCA",
]

DATE_COLUMNS = [
    "ADAS_DATE",
    "CDR_DATE",
    "MMSE_DATE",
    "MOCA_DATE",
]

# --------------------------------------------------
# 1. COHERENCE GENERALE
# --------------------------------------------------

print("\n" + "=" * 60)
print("1. COHERENCE GENERALE")
print("=" * 60)

print(f"Nombre de lignes : {len(df)}")
print(f"Patients uniques : {df['PTID'].nunique()}")
print(f"PTID manquants : {df['PTID'].isna().sum()}")
print(f"Doublons PTID : {df['PTID'].duplicated().sum()}")

assert len(df) == 306
assert df["PTID"].nunique() == 306
assert df["PTID"].notna().all()

# --------------------------------------------------
# 2. DISTRIBUTIONS ET VALEURS ATYPIQUES (IQR)
# --------------------------------------------------

print("\n" + "=" * 60)
print("2. DISTRIBUTIONS DES SCORES")
print("=" * 60)

distribution_results = []
outlier_records = []

for col in SCORES:
    values = pd.to_numeric(df[col], errors="coerce").dropna()

    print(f"\n{col}")
    print(f"Effectif : {len(values)}")

    if values.empty:
        continue

    q1 = values.quantile(0.25)
    median = values.median()
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower_bound = q1 - 1.5 * iqr
    upper_bound = q3 + 1.5 * iqr

    outliers = values[
        (values < lower_bound) | (values > upper_bound)
    ]

    print(f"Moyenne : {values.mean():.2f}")
    print(f"Écart-type : {values.std():.2f}")
    print(f"Médiane : {median:.2f}")
    print(f"Q1 : {q1:.2f}")
    print(f"Q3 : {q3:.2f}")
    print(f"Minimum : {values.min():.2f}")
    print(f"Maximum : {values.max():.2f}")
    print(f"Valeurs atypiques IQR : {len(outliers)}")

    distribution_results.append({
        "variable": col,
        "count": len(values),
        "missing": df[col].isna().sum(),
        "mean": values.mean(),
        "std": values.std(),
        "median": median,
        "q1": q1,
        "q3": q3,
        "min": values.min(),
        "max": values.max(),
        "iqr_lower_bound": lower_bound,
        "iqr_upper_bound": upper_bound,
        "iqr_outliers": len(outliers),
    })

    for index, value in outliers.items():
        outlier_records.append({
            "PTID": df.loc[index, "PTID"],
            "variable": col,
            "value": value,
            "lower_bound": lower_bound,
            "upper_bound": upper_bound,
        })

pd.DataFrame(distribution_results).to_csv(
    OUTPUT_DIR / "baseline_distributions.csv",
    index=False
)

pd.DataFrame(outlier_records).to_csv(
    OUTPUT_DIR / "baseline_iqr_outliers.csv",
    index=False
)

# --------------------------------------------------
# 3. AUDIT DES DATES
# --------------------------------------------------

print("\n" + "=" * 60)
print("3. AUDIT DES DATES")
print("=" * 60)

for col in DATE_COLUMNS:
    df[col] = pd.to_datetime(df[col], errors="coerce")

    available = df[col].dropna()

    print(f"\n{col}")
    print(f"Dates disponibles : {len(available)}")
    print(f"Dates manquantes : {df[col].isna().sum()}")

    if len(available):
        print(f"Date minimale : {available.min().date()}")
        print(f"Date maximale : {available.max().date()}")

# --------------------------------------------------
# 4. ECART TEMPOREL ENTRE MODALITES
# --------------------------------------------------

print("\n" + "=" * 60)
print("4. ECART TEMPOREL ENTRE MODALITES")
print("=" * 60)

date_min = df[DATE_COLUMNS].min(axis=1)
date_max = df[DATE_COLUMNS].max(axis=1)

df["DATE_MIN"] = date_min
df["DATE_MAX"] = date_max

df["DATE_SPAN_DAYS"] = (
    df["DATE_MAX"] - df["DATE_MIN"]
).dt.days

print("\nDistribution des écarts temporels :")

print(df["DATE_SPAN_DAYS"].describe())

print("\nPatients selon l'écart entre les dates :")

for threshold in [7, 30, 60, 90]:
    count = (df["DATE_SPAN_DAYS"] <= threshold).sum()
    print(f"Écart <= {threshold} jours : {count}/306")

print(
    "Patients avec un écart > 90 jours :",
    (df["DATE_SPAN_DAYS"] > 90).sum()
)

print(
    "Patients sans aucune date :",
    df["DATE_SPAN_DAYS"].isna().sum()
)

# Export des dates et écarts par patient
df[
    ["PTID"] + DATE_COLUMNS + ["DATE_MIN", "DATE_MAX", "DATE_SPAN_DAYS"]
].to_csv(
    OUTPUT_DIR / "baseline_temporal_audit.csv",
    index=False
)

# --------------------------------------------------
# 5. RAPPORT FINAL
# --------------------------------------------------

print("\n" + "=" * 60)
print("AUDIT COGNITIF TERMINE")
print("=" * 60)

print(f"Patients conservés : {len(df)}")
print(f"Patients uniques : {df['PTID'].nunique()}")
print(f"\nRésultats enregistrés dans : {OUTPUT_DIR}")
