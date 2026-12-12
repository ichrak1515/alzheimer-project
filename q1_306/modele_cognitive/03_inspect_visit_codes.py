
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
    "ADAS": "306-ID_Image_Cohort_ADAS_11Dec2026.csv",
    "CDR": "306-ID_Image_Cohort_CDR_11Dec2026.csv",
    "MMSE": "306-ID_Image_Cohort_MMSE_11Dec2026.csv",
    "MOCA": "306-ID_Image_Cohort_MOCA_11Dec2026.csv",
}

SCORE_COLUMNS = {
    "ADAS": ["TOTSCORE", "TOTAL13"],
    "CDR": ["CDGLOBAL", "CDRSB"],
    "MMSE": ["MMSCORE"],
    "MOCA": ["MOCA"],
}

all_results = []

# ============================================================
# INSPECT VISIT CODES
# ============================================================

for name, filename in TABLES.items():

    print(f"\n{'=' * 65}")
    print(f"TABLE : {name}")
    print("=" * 65)

    df = pd.read_csv(DATA_DIR / filename, low_memory=False)

    for col in ["VISCODE", "VISCODE2"]:
        df[col] = df[col].fillna("MISSING").astype(str).str.strip().str.lower()

    date_col = "VISDATE"

    if name == "ADAS":
        date_col = "VISDATE"

    print("\nCombinaisons VISCODE / VISCODE2 :")

    combinations = (
        df.groupby(["VISCODE", "VISCODE2"], dropna=False)
        .size()
        .reset_index(name="rows")
        .sort_values("rows", ascending=False)
    )

    print(combinations.head(20).to_string(index=False))

    # Enregistrements screening (sc)
    sc = df[
        (df["VISCODE"] == "sc") |
        (df["VISCODE2"] == "sc")
    ].copy()

    print(f"\nLignes associées à sc : {len(sc)}")
    print(
        "Patients distincts sc :",
        sc["PTID"].nunique()
    )

    for score in SCORE_COLUMNS[name]:

        values = pd.to_numeric(sc[score], errors="coerce")

        print(
            f"{score} renseigné dans sc : "
            f"{values.notna().sum()} / {len(sc)}"
        )

        all_results.append({
            "table": name,
            "visit": "sc",
            "variable": score,
            "rows": len(sc),
            "patients": sc["PTID"].nunique(),
            "available_scores": values.notna().sum(),
        })

    # Échantillon des enregistrements sc
    columns = [
        "PTID", "VISCODE", "VISCODE2", date_col
    ] + SCORE_COLUMNS[name]

    print("\nExemples d'enregistrements sc :")
    print(
        sc[columns].head(10).to_string(index=False)
    )

    # Comparaison bl et sc
    for visit in ["bl", "sc"]:

        subset = df[
            (df["VISCODE"] == visit) |
            (df["VISCODE2"] == visit)
        ]

        print(
            f"\n{visit}: {len(subset)} lignes, "
            f"{subset['PTID'].nunique()} patients"
        )

# ============================================================
# SAVE
# ============================================================

pd.DataFrame(all_results).to_csv(
    OUTPUT_DIR / "screening_score_availability.csv",
    index=False
)

print("\nInspection terminée.")
