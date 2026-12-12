
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables_11Dec2026"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cognitive_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TABLES = {
    "ADAS": {
        "file": "306-ID_Image_Cohort_ADAS_11Dec2026.csv",
        "visit": "bl",
        "scores": {
            "TOTSCORE": (0, 70),
            "TOTAL13": (0, 85),
        },
    },
    "CDR": {
        "file": "306-ID_Image_Cohort_CDR_11Dec2026.csv",
        "visit": "sc",
        "scores": {
            "CDGLOBAL": (0, 3),
            "CDRSB": (0, 18),
        },
    },
    "MMSE": {
        "file": "306-ID_Image_Cohort_MMSE_11Dec2026.csv",
        "visit": "sc",
        "scores": {
            "MMSCORE": (0, 30),
        },
    },
    "MOCA": {
        "file": "306-ID_Image_Cohort_MOCA_11Dec2026.csv",
        "visit": "bl",
        "scores": {
            "MOCA": (0, 30),
        },
    },
}

results = []
invalid_records = []

for table, config in TABLES.items():

    df = pd.read_csv(
        DATA_DIR / config["file"],
        low_memory=False
    )

    df["PTID"] = df["PTID"].astype("string").str.strip()
    df["VISCODE2"] = (
        df["VISCODE2"].astype("string").str.strip().str.lower()
    )

    baseline = df[df["VISCODE2"] == config["visit"]].copy()

    print(f"\n{'=' * 60}")
    print(f"VALIDATION : {table}")
    print("=" * 60)

    for score, (minimum, maximum) in config["scores"].items():

        values = pd.to_numeric(
            baseline[score], errors="coerce"
        )

        valid = values.dropna()

        invalid_mask = (
            values.notna()
            & ((values < minimum) | (values > maximum))
        )

        invalid = baseline.loc[
            invalid_mask, ["PTID", score]
        ]

        print(f"\n{score}")
        print(f"Valeurs disponibles : {valid.count()}")
        print(f"Valeurs manquantes : {values.isna().sum()}")

        if len(valid):
            print(f"Minimum observé : {valid.min()}")
            print(f"Maximum observé : {valid.max()}")
            print(f"Moyenne : {valid.mean():.2f}")
            print(f"Écart-type : {valid.std():.2f}")

        print(f"Valeurs hors plage : {len(invalid)}")

        results.append({
            "table": table,
            "variable": score,
            "available": valid.count(),
            "missing": values.isna().sum(),
            "observed_min": valid.min() if len(valid) else None,
            "observed_max": valid.max() if len(valid) else None,
            "mean": valid.mean() if len(valid) else None,
            "std": valid.std() if len(valid) else None,
            "out_of_range": len(invalid),
        })

        for _, row in invalid.iterrows():
            invalid_records.append({
                "table": table,
                "variable": score,
                "PTID": row["PTID"],
                "value": row[score],
            })

# Sauvegarde
pd.DataFrame(results).to_csv(
    OUTPUT_DIR / "baseline_score_validation.csv",
    index=False
)

pd.DataFrame(invalid_records).to_csv(
    OUTPUT_DIR / "baseline_invalid_scores.csv",
    index=False
)

print("\n" + "=" * 60)
print("VALIDATION TERMINÉE")
print("=" * 60)
print(f"Résultats : {OUTPUT_DIR}")
