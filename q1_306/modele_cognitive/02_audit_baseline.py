
from pathlib import Path
import pandas as pd

# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables_11Dec2026"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cognitive_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TABLES = {
    "ADAS": ("306-ID_Image_Cohort_ADAS_11Dec2026.csv",
             ["TOTSCORE", "TOTAL13"]),
    "CDR": ("306-ID_Image_Cohort_CDR_11Dec2026.csv",
            ["CDGLOBAL", "CDRSB"]),
    "DXSUM": ("306-ID_Image_Cohort_DXSUM_11Dec2026.csv",
              ["DIAGNOSIS", "DXMCI", "DXAD"]),
    "MMSE": ("306-ID_Image_Cohort_MMSE_11Dec2026.csv",
             ["MMSCORE"]),
    "MOCA": ("306-ID_Image_Cohort_MOCA_11Dec2026.csv",
             ["MOCA"]),
}

baseline_results = []
missing_moca = []

# ============================================================
# 2. REFERENCE COHORT
# ============================================================

adas_path = DATA_DIR / TABLES["ADAS"][0]
adas = pd.read_csv(adas_path, low_memory=False)

reference_patients = set(
    adas["PTID"].dropna().astype(str).str.strip()
)

print(f"Cohorte de référence : {len(reference_patients)} patients")

# ============================================================
# 3. BASELINE AUDIT
# ============================================================

for table_name, (filename, scores) in TABLES.items():

    print(f"\n{'=' * 60}")
    print(f"BASELINE : {table_name}")
    print(f"{'=' * 60}")

    df = pd.read_csv(DATA_DIR / filename, low_memory=False)

    df["PTID"] = df["PTID"].astype("string").str.strip()
    df["VISCODE2"] = df["VISCODE2"].astype("string").str.strip().str.lower()

    baseline = df[df["VISCODE2"] == "bl"].copy()

    baseline_patients = set(
        baseline["PTID"].dropna().astype(str)
    )

    print(f"Lignes baseline : {len(baseline)}")
    print(f"Patients baseline : {len(baseline_patients)}")

    for score in scores:

        if score not in baseline.columns:
            continue

        numeric_score = pd.to_numeric(
            baseline[score], errors="coerce"
        )

        valid = numeric_score.dropna()

        result = {
            "table": table_name,
            "variable": score,
            "baseline_rows": len(baseline),
            "baseline_patients": len(baseline_patients),
            "available_scores": len(valid),
            "missing_scores": len(baseline) - len(valid),
            "mean": valid.mean() if len(valid) else None,
            "std": valid.std() if len(valid) else None,
            "min": valid.min() if len(valid) else None,
            "max": valid.max() if len(valid) else None,
        }

        baseline_results.append(result)

        print(
            f"{score}: {len(valid)} valeurs disponibles "
            f"| moyenne={result['mean']}"
            f" | min={result['min']} | max={result['max']}"
        )

    if table_name == "MOCA":
        missing_moca = sorted(reference_patients - baseline_patients)

# ============================================================
# 4. MISSING MOCA PATIENTS
# ============================================================

print("\n" + "=" * 60)
print("PATIENTS SANS VISITE MOCA BASELINE")
print("=" * 60)

print(f"Nombre : {len(missing_moca)}")

for patient in missing_moca:
    print(patient)

pd.DataFrame({
    "PTID": missing_moca
}).to_csv(
    OUTPUT_DIR / "patients_without_moca_baseline.csv",
    index=False
)

# ============================================================
# 5. SAVE RESULTS
# ============================================================

pd.DataFrame(baseline_results).to_csv(
    OUTPUT_DIR / "baseline_score_summary.csv",
    index=False
)

print("\nAudit baseline terminé.")
print(f"Résultats : {OUTPUT_DIR}")
