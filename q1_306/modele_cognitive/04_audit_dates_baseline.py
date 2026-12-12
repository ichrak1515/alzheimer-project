
from pathlib import Path
import pandas as pd

# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables_11Dec2026"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cognitive_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TABLES = {
    "ADAS": {
        "file": "306-ID_Image_Cohort_ADAS_11Dec2026.csv",
        "visit": "bl",
        "scores": ["TOTSCORE", "TOTAL13"],
    },
    "CDR": {
        "file": "306-ID_Image_Cohort_CDR_11Dec2026.csv",
        "visit": "sc",
        "scores": ["CDGLOBAL", "CDRSB"],
    },
    "MMSE": {
        "file": "306-ID_Image_Cohort_MMSE_11Dec2026.csv",
        "visit": "sc",
        "scores": ["MMSCORE"],
    },
    "MOCA": {
        "file": "306-ID_Image_Cohort_MOCA_11Dec2026.csv",
        "visit": "bl",
        "scores": ["MOCA"],
    },
}

# ============================================================
# EXTRACT BASELINE
# ============================================================

baseline_tables = {}

for name, config in TABLES.items():

    df = pd.read_csv(
        DATA_DIR / config["file"],
        low_memory=False
    )

    df["PTID"] = df["PTID"].astype("string").str.strip()
    df["VISCODE2"] = (
        df["VISCODE2"].astype("string").str.strip().str.lower()
    )

    baseline = df[df["VISCODE2"] == config["visit"]].copy()

    baseline["VISDATE"] = pd.to_datetime(
        baseline["VISDATE"],
        errors="coerce"
    )

    keep = ["PTID", "VISDATE"] + config["scores"]
    baseline = baseline[keep]

    baseline = baseline.rename(columns={
        "VISDATE": f"{name}_DATE"
    })

    baseline_tables[name] = baseline

    print(
        f"{name}: {len(baseline)} lignes, "
        f"{baseline['PTID'].nunique()} patients"
    )

# ============================================================
# MERGE DATES AND SCORES
# ============================================================

merged = None

for name, baseline in baseline_tables.items():

    if merged is None:
        merged = baseline.copy()
    else:
        merged = merged.merge(
            baseline,
            on="PTID",
            how="outer",
            validate="one_to_one"
        )

# ============================================================
# DATE DIFFERENCES
# ============================================================

date_columns = [
    "ADAS_DATE",
    "CDR_DATE",
    "MMSE_DATE",
    "MOCA_DATE"
]

for col in date_columns:
    if col not in merged.columns:
        merged[col] = pd.NaT

# Étendue entre la première et la dernière date disponible
merged["FIRST_DATE"] = merged[date_columns].min(axis=1)
merged["LAST_DATE"] = merged[date_columns].max(axis=1)

merged["DATE_SPAN_DAYS"] = (
    merged["LAST_DATE"] - merged["FIRST_DATE"]
).dt.days

# Écarts par rapport à la date ADAS
for col in ["CDR_DATE", "MMSE_DATE", "MOCA_DATE"]:

    merged[f"DELTA_{col.replace('_DATE', '')}_ADAS"] = (
        merged[col] - merged["ADAS_DATE"]
    ).dt.days

# ============================================================
# SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("AUDIT DES DATES DE BASELINE")
print("=" * 60)

print(f"Patients dans le dataset fusionné : {len(merged)}")

for col in date_columns:

    valid = merged[col].notna().sum()

    print(f"{col}: {valid} dates disponibles")

valid_span = merged["DATE_SPAN_DAYS"].dropna()

print("\nÉtendue des dates entre modalités :")

if len(valid_span):

    print(f"Moyenne : {valid_span.mean():.2f} jours")
    print(f"Médiane : {valid_span.median():.2f} jours")
    print(f"Maximum : {valid_span.max()} jours")

    print("\nRépartition des écarts :")

    for threshold in [7, 30, 60, 90, 180]:
        count = (valid_span <= threshold).sum()
        print(f"<= {threshold} jours : {count} patients")

# ============================================================
# SAVE
# ============================================================

merged.to_csv(
    OUTPUT_DIR / "baseline_dates_comparison.csv",
    index=False
)

print("\nPatients avec un écart supérieur à 90 jours :")

outliers = merged[merged["DATE_SPAN_DAYS"] > 90]

print(
    outliers[
        ["PTID"] + date_columns + ["DATE_SPAN_DAYS"]
    ].to_string(index=False)
)

print(f"\nRésultat enregistré dans : {OUTPUT_DIR}")
