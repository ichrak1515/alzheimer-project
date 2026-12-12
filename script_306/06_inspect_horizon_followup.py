
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CHEMINS ET CHARGEMENT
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
# 2. COHORTE MCI A LA BASELINE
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
print("1. PARTICIPANTS AVEC DATE DE BASELINE MANQUANTE")
print("=" * 75)

missing = baseline[baseline["BASELINE_DATE"].isna()]

print("Nombre :", len(missing))
print(missing.to_string(index=False))

# ============================================================
# 3. PREPARATION DU SUIVI
# ============================================================

followup = df.merge(baseline, on="RID", how="inner")

followup = followup.dropna(
    subset=["EXAMDATE", "BASELINE_DATE"]
).copy()

followup["ELAPSED_MONTHS"] = (
    (followup["EXAMDATE"] - followup["BASELINE_DATE"]).dt.days
    / 30.4375
)

followup = followup[
    followup["ELAPSED_MONTHS"] >= 0
].copy()

# Une ligne par participant et par visite, triée chronologiquement
followup = followup.sort_values(["RID", "EXAMDATE"])

# ============================================================
# 4. ANALYSE DE LA COUVERTURE PAR HORIZON
# ============================================================

print("\n" + "=" * 75)
print("2. COUVERTURE DES HORIZONS")
print("=" * 75)

for horizon in [24, 36, 48]:

    print(f"\n--- HORIZON {horizon} MOIS ---")

    # Participants ayant au moins une visite à partir de l'horizon
    after = followup[
        followup["ELAPSED_MONTHS"] >= horizon
    ]

    print(
        "Participants avec au moins une visite à partir de cet horizon :",
        after["RID"].nunique()
    )

    # Participants ayant une visite dans une fenêtre +/- 6 mois
    near = followup[
        followup["ELAPSED_MONTHS"].between(
            horizon - 6, horizon + 6
        )
    ]

    print(
        "Participants avec une visite dans la fenêtre +/- 6 mois :",
        near["RID"].nunique()
    )

    # Distance à l'horizon de la visite la plus proche
    nearest = followup.copy()
    nearest["DISTANCE_TO_HORIZON"] = (
        nearest["ELAPSED_MONTHS"] - horizon
    ).abs()

    nearest = nearest.loc[
        nearest.groupby("RID")["DISTANCE_TO_HORIZON"].idxmin()
    ]

    print("Participants avec une visite à moins de 3 mois :",
          (nearest["DISTANCE_TO_HORIZON"] <= 3).sum())

    print("Participants avec une visite à moins de 6 mois :",
          (nearest["DISTANCE_TO_HORIZON"] <= 6).sum())

# ============================================================
# 5. DERNIERE VISITE DE CHAQUE PARTICIPANT
# ============================================================

print("\n" + "=" * 75)
print("3. DIAGNOSTIC A LA DERNIERE VISITE")
print("=" * 75)

last_visits = (
    followup.sort_values(["RID", "EXAMDATE"])
    .groupby("RID")
    .tail(1)
)

print("Participants :", last_visits["RID"].nunique())

print("\nDiagnostics à la dernière visite :")
print(
    last_visits["DIAGNOSIS"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nPhases de la dernière visite :")
print(last_visits["PHASE"].value_counts(dropna=False))

print("\nExemples de dernières visites :")
print(
    last_visits[
        [
            "RID",
            "BASELINE_PHASE",
            "PHASE",
            "EXAMDATE",
            "ELAPSED_MONTHS",
            "DIAGNOSIS",
            "DXDDUE",
            "DXAD"
        ]
    ].head(20).to_string(index=False)
)

# ============================================================
# 6. EXPORT DES DERNIERES VISITES
# ============================================================

OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

last_visits.to_csv(
    OUTPUT_DIR / "mci_last_visits.csv",
    index=False
)

print("\n" + "=" * 75)
print("ANALYSE TERMINEE")
print("=" * 75)
print("Fichier exporté :", OUTPUT_DIR / "mci_last_visits.csv")
