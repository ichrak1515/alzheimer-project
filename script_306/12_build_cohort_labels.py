
from pathlib import Path
import shutil
import numpy as np
import pandas as pd

# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

INPUT_FILE = DATA_DIR / "757-ID_Subject_Cohort_DXSUM_14Nov2026.csv"
OUTPUT_FILE = OUTPUT_DIR / "cohort_labels_24_36_48_months.csv"
BACKUP_FILE = OUTPUT_DIR / "cohort_labels_24_36_48_months_v1_backup.csv"

HORIZONS = [24, 36, 48]
DAYS_PER_MONTH = 30.4375

if not INPUT_FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {INPUT_FILE}")

# Sauvegarde de l'ancienne version une seule fois
if OUTPUT_FILE.exists() and not BACKUP_FILE.exists():
    shutil.copy(OUTPUT_FILE, BACKUP_FILE)
    print("Ancienne version sauvegardée :", BACKUP_FILE)

# ============================================================
# 2. CHARGEMENT ET PREPARATION
# ============================================================

print("=" * 75)
print("1. CHARGEMENT DES DONNEES")
print("=" * 75)

df = pd.read_csv(INPUT_FILE, low_memory=False)

REQUIRED_COLUMNS = [
    "RID", "PTID", "PHASE", "VISCODE2",
    "EXAMDATE", "DIAGNOSIS", "DXAD", "DXDDUE",
]

missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]

if missing_columns:
    raise ValueError(
        f"Colonnes absentes de {INPUT_FILE.name} : {missing_columns}\n"
        f"Colonnes disponibles : {list(df.columns)}"
    )

df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")

for col in ["DIAGNOSIS", "DXAD", "DXDDUE"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Normalisation du code de visite
df["VISCODE2_NORM"] = df["VISCODE2"].astype(str).str.strip().str.lower()

# Normalisation de la phase
df["PHASE_NORM"] = df["PHASE"].astype(str).str.strip().str.upper()

print("Nombre de lignes DXSUM :", len(df))
print("Participants uniques :", df["RID"].nunique())

# ============================================================
# 3. COHORTE MCI A LA BASELINE
# ============================================================

print("\n" + "=" * 75)
print("2. CONSTRUCTION DE LA COHORTE")
print("=" * 75)

mci_bl_all = df.loc[
    df["VISCODE2_NORM"].eq("bl") & df["DIAGNOSIS"].eq(2),
    ["RID", "PHASE", "EXAMDATE", "DIAGNOSIS"]
].copy()

print("MCI avec VISCODE2 = bl (toutes lignes) :", len(mci_bl_all))
print("RID uniques :", mci_bl_all["RID"].nunique())

missing_date = mci_bl_all[mci_bl_all["EXAMDATE"].isna()]
print("Lignes baseline sans date (exclues) :", len(missing_date))

if len(missing_date) > 0:
    print("RID concernés :", sorted(missing_date["RID"].unique()))

baseline = (
    mci_bl_all.dropna(subset=["EXAMDATE"])
    .sort_values("EXAMDATE")
    .drop_duplicates(subset="RID", keep="first")
    .rename(columns={
        "PHASE": "BASELINE_PHASE",
        "EXAMDATE": "BASELINE_DATE",
        "DIAGNOSIS": "BASELINE_DIAGNOSIS"
    })
)

print("Participants MCI avec date baseline :", len(baseline))

# MCI à la première visite chronologique mais sans ligne "bl"
first_visit = (
    df.dropna(subset=["RID", "EXAMDATE"])
    .sort_values("EXAMDATE")
    .drop_duplicates("RID", keep="first")
)

mci_first = set(first_visit.loc[first_visit["DIAGNOSIS"].eq(2), "RID"])
extra_mci = sorted(mci_first - set(mci_bl_all["RID"]))

print(
    "MCI à la 1re visite sans ligne bl (non inclus) :",
    len(extra_mci),
    extra_mci
)

# ============================================================
# 4. RATTACHER LES VISITES A LA BASELINE
# ============================================================

print("\n" + "=" * 75)
print("3. CALCUL DU SUIVI")
print("=" * 75)

visits = df.merge(
    baseline[["RID", "BASELINE_DATE"]],
    on="RID",
    how="inner"
)

visits["ELAPSED_MONTHS"] = (
    (visits["EXAMDATE"] - visits["BASELINE_DATE"]).dt.days
    / DAYS_PER_MONTH
)

visits = visits.loc[
    visits["EXAMDATE"].notna() & visits["ELAPSED_MONTHS"].ge(0)
].copy()

diagnostic_visits = visits.loc[
    visits["DIAGNOSIS"].isin([1, 2, 3])
].copy()

last_diagnostic = (
    diagnostic_visits
    .sort_values(["RID", "EXAMDATE"])
    .groupby("RID", as_index=False)
    .tail(1)
    [["RID", "EXAMDATE", "ELAPSED_MONTHS", "DIAGNOSIS", "PHASE", "VISCODE2"]]
    .rename(columns={
        "EXAMDATE": "LAST_DIAGNOSTIC_DATE",
        "ELAPSED_MONTHS": "LAST_FOLLOWUP_MONTHS",
        "DIAGNOSIS": "LAST_DIAGNOSIS",
        "PHASE": "LAST_DIAGNOSTIC_PHASE",
        "VISCODE2": "LAST_VISCODE2"
    })
)

print(
    "Participants avec suivi diagnostique valide :",
    last_diagnostic["RID"].nunique()
)

# ============================================================
# 5. EVENEMENTS DE DEMENCE
# ============================================================

print("\n" + "=" * 75)
print("4. EVENEMENTS DE DEMENCE")
print("=" * 75)

dementia = visits["DIAGNOSIS"].eq(3)
adni1 = visits["PHASE_NORM"].eq("ADNI1")

# Démence due à la maladie d'Alzheimer
ad_mask = dementia & (
    (adni1 & visits["DXAD"].eq(1))
    | (~adni1 & visits["DXDDUE"].eq(1))
)

# Démence d'une autre cause
other_mask = dementia & ~adni1 & visits["DXDDUE"].eq(2)

# Démence dont l'étiologie n'est pas établie
unclassified_mask = dementia & ~ad_mask & ~other_mask


def first_event(mask, name):
    ev = (
        visits.loc[mask]
        .sort_values(["RID", "EXAMDATE"])
        .groupby("RID", as_index=False)
        .head(1)
    )

    return ev[
        ["RID", "EXAMDATE", "ELAPSED_MONTHS", "PHASE", "VISCODE2"]
    ].rename(
        columns={
            "EXAMDATE": f"FIRST_{name}_DATE",
            "ELAPSED_MONTHS": f"FIRST_{name}_MONTHS",
            "PHASE": f"FIRST_{name}_PHASE",
            "VISCODE2": f"FIRST_{name}_VISCODE2",
        }
    )


first_ad = first_event(ad_mask, "AD")
first_other = first_event(other_mask, "OTHER")
first_unclassified = first_event(unclassified_mask, "UNCLASSIFIED")

print("Participants avec conversion Alzheimer :", first_ad["RID"].nunique())
print("Participants avec démence d'autre cause :", first_other["RID"].nunique())
print(
    "Participants avec démence non classée :",
    first_unclassified["RID"].nunique()
)

# Premier retour à un diagnostic cognitivement normal
first_cn = (
    visits.loc[visits["DIAGNOSIS"].eq(1)]
    .sort_values(["RID", "EXAMDATE"])
    .groupby("RID", as_index=False)
    .head(1)[["RID", "ELAPSED_MONTHS"]]
    .rename(columns={"ELAPSED_MONTHS": "FIRST_CN_MONTHS"})
)

# ============================================================
# 6. TABLEAU INDIVIDUEL
# ============================================================

cohort = baseline.copy()

for part in [
    first_ad,
    first_other,
    first_unclassified,
    first_cn,
    last_diagnostic
]:
    cohort = cohort.merge(part, on="RID", how="left")

# ============================================================
# 7. ATTRIBUTION DES LABELS
# ============================================================
# pMCI               : premier événement dans l'horizon = conversion AD seule
# competing_event    : démence d'autre cause en premier ou à égalité avec AD
# ambiguous_dementia : démence non classée en premier dans l'horizon
# sMCI               : aucun événement et suivi diagnostique >= horizon
# unknown            : aucun événement et suivi trop court

def assign_label(row, horizon):
    events = {}

    for name in ["AD", "OTHER", "UNCLASSIFIED"]:
        t = row[f"FIRST_{name}_MONTHS"]

        if pd.notna(t) and t <= horizon:
            events[name] = t

    if events:
        earliest = min(events.values())
        first = [n for n, t in events.items() if t == earliest]

        if "UNCLASSIFIED" in first:
            return "ambiguous_dementia"

        if "AD" in first and "OTHER" not in first:
            return "pMCI"

        return "competing_event"

    last = row["LAST_FOLLOWUP_MONTHS"]

    if pd.notna(last) and last >= horizon:
        return "sMCI"

    return "unknown"


print("\n" + "=" * 75)
print("5. ATTRIBUTION DES LABELS")
print("=" * 75)

for horizon in HORIZONS:
    cohort[f"LABEL_{horizon}M"] = cohort.apply(
        lambda r: assign_label(r, horizon), axis=1
    )

    # Cible binaire : 1 = pMCI, 0 = sMCI, vide sinon
    cohort[f"TARGET_{horizon}M"] = cohort[f"LABEL_{horizon}M"].map(
        {"pMCI": 1, "sMCI": 0}
    )

    # Retour à un diagnostic normal avant l'horizon
    cohort[f"CN_REVERSION_{horizon}M"] = (
        cohort["FIRST_CN_MONTHS"].le(horizon).fillna(False).astype(int)
    )

cohort["ELIGIBLE_SAMPLE_48M"] = cohort["LABEL_48M"].isin(
    ["pMCI", "sMCI"]
).astype(int)

# ============================================================
# 8. EFFECTIFS ET COHERENCE
# ============================================================

print("\n" + "=" * 75)
print("6. EFFECTIFS PAR HORIZON")
print("=" * 75)

order = [
    "pMCI",
    "sMCI",
    "competing_event",
    "ambiguous_dementia",
    "unknown"
]

for horizon in HORIZONS:
    col = f"LABEL_{horizon}M"
    counts = cohort[col].value_counts()

    print(f"\n--- HORIZON {horizon} MOIS ---")

    for label in order:
        print(f"{label:20s} : {counts.get(label, 0)}")

    print("Total :", counts.sum())

    smci = cohort[cohort[col].eq("sMCI")]

    print(
        "sMCI ayant un retour à CN avant l'horizon :",
        int(smci[f"CN_REVERSION_{horizon}M"].sum())
    )

print("\n" + "=" * 75)
print("7. VERIFICATIONS")
print("=" * 75)

print("Nombre de RID :", cohort["RID"].nunique())
print("Nombre de lignes :", len(cohort))
print("RID dupliqués :", cohort["RID"].duplicated().sum())
print("Dates baseline manquantes :", cohort["BASELINE_DATE"].isna().sum())

# Cohérence entre horizons
s48 = cohort["LABEL_48M"].eq("sMCI")

print(
    "sMCI 48M non sMCI à 36M :",
    int((s48 & cohort["LABEL_36M"].ne("sMCI")).sum())
)

print(
    "sMCI 48M non sMCI à 24M :",
    int((s48 & cohort["LABEL_24M"].ne("sMCI")).sum())
)

p24 = cohort["LABEL_24M"].eq("pMCI")

print(
    "pMCI 24M non pMCI à 36M :",
    int((p24 & cohort["LABEL_36M"].ne("pMCI")).sum())
)

print(
    "pMCI 24M non pMCI à 48M :",
    int((p24 & cohort["LABEL_48M"].ne("pMCI")).sum())
)

print(
    "Echantillon éligible 48 mois (pMCI + sMCI) :",
    int(cohort["ELIGIBLE_SAMPLE_48M"].sum())
)

# ============================================================
# 9. COMPARAISON AVEC L'ANCIENNE VERSION
# ============================================================

if BACKUP_FILE.exists():
    print("\n" + "=" * 75)
    print("8. COMPARAISON AVEC L'ANCIENNE VERSION")
    print("=" * 75)

    old = pd.read_csv(BACKUP_FILE, low_memory=False)

    old_ids = set(old["RID"])
    new_ids = set(cohort["RID"])

    print("Participants ancienne version :", len(old_ids))
    print("Participants nouvelle version :", len(new_ids))
    print("Dans l'ancienne mais pas la nouvelle :", len(old_ids - new_ids))
    print("Dans la nouvelle mais pas l'ancienne :", len(new_ids - old_ids))

    for horizon in HORIZONS:
        col = f"LABEL_{horizon}M"

        if col not in old.columns:
            continue

        comp = cohort[["RID", col]].merge(
            old[["RID", col]], on="RID", suffixes=("_new", "_old")
        )

        print(
            f"\n--- HORIZON {horizon} MOIS "
            "(lignes : ancien, colonnes : nouveau) ---"
        )

        print(
            pd.crosstab(
                comp[f"{col}_old"],
                comp[f"{col}_new"],
                margins=True
            )
        )

# ============================================================
# 10. SAUVEGARDE
# ============================================================

cohort.to_csv(OUTPUT_FILE, index=False, encoding="utf-8-sig")

print("\n" + "=" * 75)
print("9. SAUVEGARDE")
print("=" * 75)
print("Fichier sauvegardé :", OUTPUT_FILE)
print("Nombre de participants :", len(cohort))
print("\nANALYSE TERMINEE")
