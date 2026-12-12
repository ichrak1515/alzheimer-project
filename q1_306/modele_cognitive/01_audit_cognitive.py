
from pathlib import Path
import pandas as pd

# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables_11Dec2026"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "cognitive_audit"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. TABLE CONFIGURATION
# ============================================================

TABLES = {
    "ADAS": {
        "file": "306-ID_Image_Cohort_ADAS_11Dec2026.csv",
        "date": "VISDATE",
        "scores": ["TOTSCORE", "TOTAL13"],
    },
    "CDR": {
        "file": "306-ID_Image_Cohort_CDR_11Dec2026.csv",
        "date": "VISDATE",
        "scores": ["CDGLOBAL", "CDRSB"],
    },
    "DXSUM": {
        "file": "306-ID_Image_Cohort_DXSUM_11Dec2026.csv",
        "date": "EXAMDATE",
        "scores": ["DIAGNOSIS", "DXMCI", "DXAD"],
    },
    "MMSE": {
        "file": "306-ID_Image_Cohort_MMSE_11Dec2026.csv",
        "date": "VISDATE",
        "scores": ["MMSCORE"],
    },
    "MOCA": {
        "file": "306-ID_Image_Cohort_MOCA_11Dec2026.csv",
        "date": "VISDATE",
        "scores": ["MOCA"],
    },
}

# ============================================================
# 3. AUDIT
# ============================================================

summary = []
score_results = []
visit_results = []
duplicate_results = []

all_patient_sets = {}

for table_name, config in TABLES.items():

    file_path = DATA_DIR / config["file"]

    print(f"\n{'=' * 60}")
    print(f"AUDIT : {table_name}")
    print(f"{'=' * 60}")

    if not file_path.exists():
        print(f"Fichier introuvable : {file_path}")
        continue

    df = pd.read_csv(file_path, low_memory=False)

    required_columns = ["PTID", "VISCODE2", config["date"]]
    missing_columns = [
        col for col in required_columns if col not in df.columns
    ]

    if missing_columns:
        print(f"Colonnes manquantes : {missing_columns}")
        continue

    # Normalisation des identifiants
    df["PTID"] = df["PTID"].astype("string").str.strip()

    patients = set(df["PTID"].dropna().unique())
    all_patient_sets[table_name] = patients

    # Informations générales
    n_rows = len(df)
    n_patients = len(patients)
    missing_ptid = int(df["PTID"].isna().sum())
    missing_dates = int(df[config["date"]].isna().sum())

    # Doublons patient-visite
    duplicate_mask = df.duplicated(
        subset=["PTID", "VISCODE2"],
        keep=False
    )

    duplicate_groups = (
        df.loc[duplicate_mask, ["PTID", "VISCODE2"]]
        .drop_duplicates()
    )

    for _, row in duplicate_groups.iterrows():
        duplicate_results.append({
            "table": table_name,
            "PTID": row["PTID"],
            "VISCODE2": row["VISCODE2"],
        })

    summary.append({
        "table": table_name,
        "rows": n_rows,
        "unique_patients": n_patients,
        "missing_PTID": missing_ptid,
        "missing_dates": missing_dates,
        "duplicate_patient_visit_groups": len(duplicate_groups),
    })

    print(f"Nombre de lignes : {n_rows}")
    print(f"Patients distincts : {n_patients}")
    print(f"PTID manquants : {missing_ptid}")
    print(f"Dates manquantes : {missing_dates}")
    print(f"Groupes patient-visite dupliqués : {len(duplicate_groups)}")

    # Disponibilité des scores
    print("\nDisponibilité des variables :")

    for score in config["scores"]:

        if score not in df.columns:
            print(f"{score} : colonne absente")
            continue

        available = int(df[score].notna().sum())

        score_results.append({
            "table": table_name,
            "variable": score,
            "available_values": available,
            "missing_values": n_rows - available,
            "availability_percent": round(
                available / n_rows * 100, 2
            ) if n_rows else 0,
        })

        print(f"{score} : {available} / {n_rows}")

    # Répartition des visites
    print("\nRépartition des visites :")

    visits = (
        df["VISCODE2"]
        .fillna("MISSING")
        .value_counts()
        .sort_index()
    )

    for visit, count in visits.items():
        print(f"{visit} : {count}")

        visit_results.append({
            "table": table_name,
            "VISCODE2": visit,
            "count": count,
        })

# ============================================================
# 4. CROSS-TABLE PATIENT COVERAGE
# ============================================================

coverage_results = []

for table_name, patients in all_patient_sets.items():
    coverage_results.append({
        "table": table_name,
        "patients_present": len(patients),
    })

# Patients communs aux cinq tables auditées
if len(all_patient_sets) == len(TABLES):

    common_patients = set.intersection(
        *all_patient_sets.values()
    )

    print("\n" + "=" * 60)
    print("COUVERTURE COMMUNE")
    print("=" * 60)
    print(
        f"Patients présents dans les 5 tables : "
        f"{len(common_patients)}"
    )

    pd.DataFrame({
        "PTID": sorted(common_patients)
    }).to_csv(
        OUTPUT_DIR / "patients_common_5_tables.csv",
        index=False
    )

# ============================================================
# 5. SAVE RESULTS
# ============================================================

pd.DataFrame(summary).to_csv(
    OUTPUT_DIR / "table_summary.csv", index=False
)

pd.DataFrame(score_results).to_csv(
    OUTPUT_DIR / "score_availability.csv", index=False
)

pd.DataFrame(visit_results).to_csv(
    OUTPUT_DIR / "visit_distribution.csv", index=False
)

pd.DataFrame(duplicate_results).to_csv(
    OUTPUT_DIR / "duplicate_patient_visits.csv", index=False
)

pd.DataFrame(coverage_results).to_csv(
    OUTPUT_DIR / "patient_coverage.csv", index=False
)

print("\n" + "=" * 60)
print("AUDIT TERMINÉ")
print("=" * 60)
print(f"Résultats enregistrés dans : {OUTPUT_DIR}")
