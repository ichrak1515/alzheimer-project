
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

INPUT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "resnet_cohort_audit.csv"
)

OUTPUT_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "resnet18_2d_augmented"
    / "mri_date_audit.csv"
)

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"Cohorte introuvable : {INPUT_PATH}"
    )

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

df = pd.read_csv(INPUT_PATH)

required_columns = [
    "PTID",
    "target",
    "label",
    "image_date",
    "baseline_date"
]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans la cohorte : {missing_columns}"
    )

print("\n========== DONNEES CHARGEES ==========")
print("Nombre de participants :", len(df))

# ============================================================
# 3. CONVERSION DES DATES
# ============================================================

df["image_date"] = pd.to_datetime(
    df["image_date"],
    errors="coerce"
)

df["baseline_date"] = pd.to_datetime(
    df["baseline_date"],
    errors="coerce"
)

# Différence en jours :
# positive = IRM après baseline
# negative = IRM avant baseline
# zero = même jour

df["image_minus_baseline_days"] = (
    df["image_date"] - df["baseline_date"]
).dt.days

# ============================================================
# 4. AUDIT DES DATES IRM
# ============================================================

print("\n========== AUDIT DES DATES IRM ==========")

print("Nombre de participants :", len(df))

print(
    "Dates IRM manquantes :",
    df["image_date"].isna().sum()
)

print(
    "Dates baseline manquantes :",
    df["baseline_date"].isna().sum()
)

print(
    "IRM après baseline :",
    (df["image_minus_baseline_days"] > 0).sum()
)

print(
    "IRM le jour de la baseline :",
    (df["image_minus_baseline_days"] == 0).sum()
)

print(
    "IRM avant baseline :",
    (df["image_minus_baseline_days"] < 0).sum()
)

# ============================================================
# 5. DISTRIBUTION DES DELAIS
# ============================================================

print("\n========== DISTRIBUTION DES DELAIS ==========")

print(
    df["image_minus_baseline_days"].describe()
)

# ============================================================
# 6. DELAIS PAR CLASSE
# ============================================================

print("\n========== DELAIS PAR CLASSE ==========")

print(
    df.groupby("label")[
        "image_minus_baseline_days"
    ].describe()
)

# ============================================================
# 7. IRM APRES BASELINE
# ============================================================

print("\n========== IRM APRÈS BASELINE ==========")

after = df[
    df["image_minus_baseline_days"] > 0
]

print(
    after[
        [
            "PTID",
            "target",
            "label",
            "image_date",
            "baseline_date",
            "image_minus_baseline_days"
        ]
    ].to_string(index=False)
)

# ============================================================
# 8. CHAMPS IRM
# ============================================================

print("\n========== CHAMPS IRM ==========")

if "field_strength" in df.columns:
    print(
        df["field_strength"].value_counts(dropna=False)
    )
else:
    print("Colonne field_strength absente.")

# ============================================================
# 9. VERIFICATION DES DATES MANQUANTES
# ============================================================

print("\n========== VERIFICATION DES DATES ==========")

missing_dates = df[
    df["image_date"].isna()
    | df["baseline_date"].isna()
]

print("Participants avec date manquante :", len(missing_dates))

if not missing_dates.empty:
    print(
        missing_dates[
            ["PTID", "image_date", "baseline_date"]
        ].to_string(index=False)
    )

# ============================================================
# 10. SAUVEGARDE DU RAPPORT
# ============================================================

df.to_csv(OUTPUT_PATH, index=False)

print("\nRapport sauvegardé :", OUTPUT_PATH)
print("\n========== FIN AUDIT ==========")
