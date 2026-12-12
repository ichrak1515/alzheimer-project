from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables_11Dec2026"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cognitive_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def load_baseline(filename, visit_code, columns, prefix):
    df = pd.read_csv(DATA_DIR / filename, low_memory=False)

    df["PTID"] = df["PTID"].astype("string").str.strip()
    df["VISCODE2"] = (
        df["VISCODE2"].astype("string").str.strip().str.lower()
    )

    baseline = df.loc[
        df["VISCODE2"] == visit_code,
        ["PTID", "VISDATE"] + columns
    ].copy()

    baseline = baseline.rename(columns={
        "VISDATE": f"{prefix}_DATE",
        **{col: f"{prefix}_{col}" for col in columns}
    })

    baseline[f"{prefix}_DATE"] = pd.to_datetime(
        baseline[f"{prefix}_DATE"], errors="coerce"
    )

    if baseline["PTID"].duplicated().any():
        raise ValueError(f"Doublons PTID détectés dans {prefix}")

    return baseline


adas = load_baseline(
    "306-ID_Image_Cohort_ADAS_11Dec2026.csv",
    "bl",
    ["TOTSCORE", "TOTAL13"],
    "ADAS"
)

cdr = load_baseline(
    "306-ID_Image_Cohort_CDR_11Dec2026.csv",
    "sc",
    ["CDGLOBAL", "CDRSB"],
    "CDR"
)

mmse = load_baseline(
    "306-ID_Image_Cohort_MMSE_11Dec2026.csv",
    "sc",
    ["MMSCORE"],
    "MMSE"
)

moca = load_baseline(
    "306-ID_Image_Cohort_MOCA_11Dec2026.csv",
    "bl",
    ["MOCA"],
    "MOCA"
)

# Cohorte de référence : 306 patients
cognitive = adas.copy()

# Fusion sans supprimer de patients
for modality in [cdr, mmse, moca]:
    cognitive = cognitive.merge(
        modality,
        on="PTID",
        how="left",
        validate="one_to_one"
    )

# Contrôles
assert len(cognitive) == 306
assert cognitive["PTID"].nunique() == 306
assert not cognitive["PTID"].isna().any()

output_file = OUTPUT_DIR / "cognitive_baseline_306.csv"
cognitive.to_csv(output_file, index=False)

print("\n" + "=" * 60)
print("DATASET COGNITIF BASELINE")
print("=" * 60)

print(f"Nombre de lignes : {len(cognitive)}")
print(f"Patients uniques : {cognitive['PTID'].nunique()}")

print("\nValeurs manquantes :")
print(cognitive.isna().sum())

print("\nPatients avec score par modalité :")
for col in [
    "ADAS_TOTSCORE",
    "CDR_CDGLOBAL",
    "MMSE_MMSCORE",
    "MOCA_MOCA"
]:
    print(f"{col} : {cognitive[col].notna().sum()} / 306")

print(f"\nFichier créé : {output_file}")