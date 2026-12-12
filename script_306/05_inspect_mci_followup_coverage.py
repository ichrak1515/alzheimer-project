
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CHEMINS ET CHARGEMENT DES DONNEES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

FILE = DATA_DIR / "Fully_Processed_FDG_PET_DXSUM_14Nov2026.csv"

if not FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {FILE}")

df = pd.read_csv(FILE, low_memory=False)

df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
df["DIAGNOSIS"] = pd.to_numeric(df["DIAGNOSIS"], errors="coerce")

# ============================================================
# 2. CONSTRUCTION DE LA COHORTE MCI A LA BASELINE
# ============================================================

baseline = df[
    (df["VISCODE2"].astype(str).str.lower() == "bl")
    & (df["DIAGNOSIS"] == 2)
].copy()

baseline = baseline.drop_duplicates(subset="RID")

baseline = baseline[["RID", "PHASE", "EXAMDATE"]].rename(
    columns={
        "PHASE": "BASELINE_PHASE",
        "EXAMDATE": "BASELINE_DATE"
    }
)

print("=" * 75)
print("1. COHORTE MCI A LA BASELINE")
print("=" * 75)

print("Nombre de participants :", len(baseline))
print("\nRépartition par phase :")
print(baseline["BASELINE_PHASE"].value_counts(dropna=False))

print("\nDates de baseline manquantes :", baseline["BASELINE_DATE"].isna().sum())

# ============================================================
# 3. RATTACHEMENT DE TOUTES LES VISITES
# ============================================================

followup = df.merge(
    baseline,
    on="RID",
    how="inner"
)

followup = followup.dropna(subset=["EXAMDATE", "BASELINE_DATE"]).copy()

followup["ELAPSED_DAYS"] = (
    followup["EXAMDATE"] - followup["BASELINE_DATE"]
).dt.days

followup["ELAPSED_MONTHS"] = (
    followup["ELAPSED_DAYS"] / 30.4375
)

# Garder uniquement les visites à partir de la baseline
followup = followup[followup["ELAPSED_DAYS"] >= 0].copy()

print("\n" + "=" * 75)
print("2. VISITES DISPONIBLES APRES LA BASELINE")
print("=" * 75)

print("Nombre de lignes de suivi :", len(followup))
print("Participants avec au moins une visite :", followup["RID"].nunique())

print("\nRépartition des visites par phase :")
print(followup["PHASE"].value_counts(dropna=False))

# ============================================================
# 4. DUREE MAXIMALE DE SUIVI PAR PARTICIPANT
# ============================================================

max_followup = (
    followup.groupby("RID")["ELAPSED_MONTHS"]
    .max()
    .rename("MAX_FOLLOWUP_MONTHS")
)

coverage = baseline.merge(
    max_followup,
    on="RID",
    how="left"
)

print("\n" + "=" * 75)
print("3. DUREE MAXIMALE DE SUIVI")
print("=" * 75)

print("Participants sans suivi exploitable :",
      coverage["MAX_FOLLOWUP_MONTHS"].isna().sum())

for horizon in [24, 36, 48]:
    count = (
        coverage["MAX_FOLLOWUP_MONTHS"] >= horizon
    ).sum()

    print(
        f"Suivi d'au moins {horizon} mois : "
        f"{count} participants"
    )

print("\nStatistiques de suivi :")
print(coverage["MAX_FOLLOWUP_MONTHS"].describe())

# ============================================================
# 5. VISITES AUTOUR DES HORIZONS 24, 36 ET 48 MOIS
# ============================================================

print("\n" + "=" * 75)
print("4. DISPONIBILITE DES VISITES AUTOUR DES HORIZONS")
print("=" * 75)

# Fenetres exploratoires : +/- 6 mois
for horizon in [24, 36, 48]:

    lower = horizon - 6
    upper = horizon + 6

    visits_window = followup[
        followup["ELAPSED_MONTHS"].between(lower, upper)
    ]

    participants = visits_window["RID"].nunique()

    print(
        f"\nHorizon {horizon} mois "
        f"(fenetre {lower}-{upper} mois)"
    )

    print("Participants avec une visite dans la fenetre :", participants)

    print("Diagnostics observes :")
    print(visits_window["DIAGNOSIS"].value_counts(dropna=False).sort_index())

# ============================================================
# 6. VERIFICATION DES VISITES ADNI4
# ============================================================

print("\n" + "=" * 75)
print("5. VISITES ADNI4 DANS LA COHORTE MCI")
print("=" * 75)

adni4_visits = followup[followup["PHASE"] == "ADNI4"]

print("Nombre de visites ADNI4 :", len(adni4_visits))
print("Participants MCI baseline ayant une visite ADNI4 :",
      adni4_visits["RID"].nunique())

# ============================================================
# 7. EXPORT DES RESULTATS EXPLORATOIRES
# ============================================================

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

coverage.to_csv(
    OUTPUT_DIR / "mci_followup_coverage.csv",
    index=False
)

print("\n" + "=" * 75)
print("ANALYSE TERMINEE")
print("=" * 75)
print("Fichier exporte :", OUTPUT_DIR / "mci_followup_coverage.csv")
