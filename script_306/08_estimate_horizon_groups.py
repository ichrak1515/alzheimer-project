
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

for col in ["DIAGNOSIS", "DXAD", "DXDDUE"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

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

baseline = baseline.dropna(subset=["BASELINE_DATE"]).copy()

print("=" * 75)
print("1. COHORTE UTILISABLE")
print("=" * 75)
print("Participants :", len(baseline))

# ============================================================
# 3. RATTACHEMENT DES VISITES ET CALCUL DU SUIVI
# ============================================================

visits = df.merge(baseline, on="RID", how="inner")

visits = visits.dropna(
    subset=["EXAMDATE", "BASELINE_DATE"]
).copy()

visits["ELAPSED_MONTHS"] = (
    (visits["EXAMDATE"] - visits["BASELINE_DATE"]).dt.days
    / 30.4375
)

visits = visits[
    visits["ELAPSED_MONTHS"] >= 0
].copy()

# Visites avec un diagnostic effectivement renseigné
diagnostic_visits = visits[
    visits["DIAGNOSIS"].isin([1, 2, 3])
].copy()

# Dernière visite avec diagnostic valide
last_diagnostic = (
    diagnostic_visits
    .sort_values(["RID", "EXAMDATE"])
    .groupby("RID")
    .tail(1)
    .copy()
)

last_followup = last_diagnostic.set_index("RID")[
    "ELAPSED_MONTHS"
]

# ============================================================
# 4. EVENEMENTS DE CONVERSION ALZHEIMER
# ============================================================

adni1_conversion = (
    (visits["PHASE"] == "ADNI1")
    & (visits["DIAGNOSIS"] == 3)
    & (visits["DXAD"] == 1)
)

other_phase_conversion = (
    visits["PHASE"].isin(
        ["ADNIGO", "ADNI2", "ADNI3", "ADNI4"]
    )
    & (visits["DIAGNOSIS"] == 3)
    & (visits["DXDDUE"] == 1)
)

conversions = visits[
    adni1_conversion | other_phase_conversion
].copy()

first_conversion = (
    conversions
    .sort_values(["RID", "EXAMDATE"])
    .groupby("RID")
    .head(1)
    .set_index("RID")
)

# ============================================================
# 5. DEMENCE D'UNE AUTRE CAUSE
# ============================================================

other_dementia = visits[
    (visits["PHASE"].isin(
        ["ADNIGO", "ADNI2", "ADNI3", "ADNI4"]
    ))
    & (visits["DIAGNOSIS"] == 3)
    & (visits["DXDDUE"] == 2)
].copy()

first_other_dementia = (
    other_dementia
    .sort_values(["RID", "EXAMDATE"])
    .groupby("RID")
    .head(1)
    .set_index("RID")
)

# ============================================================
# 6. CALCUL DES GROUPES PROVISOIRES
# ============================================================

print("\n" + "=" * 75)
print("2. EFFECTIFS PROVISOIRES PAR HORIZON")
print("=" * 75)

for horizon in [24, 36, 48]:

    results = {
        "pMCI": 0,
        "sMCI": 0,
        "Événement concurrent": 0,
        "Suivi insuffisant": 0
    }

    for rid in baseline["RID"]:

        ad_time = None
        other_time = None

        if rid in first_conversion.index:
            ad_time = first_conversion.loc[
                rid, "ELAPSED_MONTHS"
            ]

        if rid in first_other_dementia.index:
            other_time = first_other_dementia.loc[
                rid, "ELAPSED_MONTHS"
            ]

        # Conversion Alzheimer avant ou à l'horizon
        ad_before = (
            ad_time is not None
            and ad_time <= horizon
        )

        # Démence d'autre cause avant ou à l'horizon
        other_before = (
            other_time is not None
            and other_time <= horizon
        )

        # Si les deux événements existent, on compare leurs dates
        if ad_before and other_before:

            if ad_time < other_time:
                results["pMCI"] += 1
            elif other_time < ad_time:
                results["Événement concurrent"] += 1
            else:
                results["Événement concurrent"] += 1

        elif ad_before:
            results["pMCI"] += 1

        elif other_before:
            results["Événement concurrent"] += 1

        else:
            # Aucun événement connu avant l'horizon.
            # On vérifie le dernier diagnostic valide.
            last_time = last_followup.get(rid, None)

            if last_time is not None and last_time >= horizon:
                results["sMCI"] += 1
            else:
                results["Suivi insuffisant"] += 1

    print(f"\n--- HORIZON {horizon} MOIS ---")

    for group, count in results.items():
        print(f"{group} : {count}")

    print("Total :", sum(results.values()))

# ============================================================
# 7. VERIFICATION DES EVENEMENTS CONCURRENTS
# ============================================================

print("\n" + "=" * 75)
print("3. VERIFICATION DES EVENEMENTS CONCURRENTS")
print("=" * 75)

print(
    "Participants avec conversion Alzheimer :",
    len(first_conversion)
)

print(
    "Participants avec démence d'autre cause :",
    len(first_other_dementia)
)

print(
    "Participants avec les deux types d'événements :",
    len(
        set(first_conversion.index)
        & set(first_other_dementia.index)
    )
)

print("\n" + "=" * 75)
print("ANALYSE TERMINEE")
print("=" * 75)
