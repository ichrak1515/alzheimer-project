
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CHARGEMENT DES DONNEES
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

FILE = DATA_DIR / "Fully_Processed_FDG_PET_DXSUM_14Nov2026.csv"

if not FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {FILE}")

df = pd.read_csv(FILE, low_memory=False)

df["EXAMDATE"] = pd.to_datetime(df["EXAMDATE"], errors="coerce")
df["DIAGNOSIS"] = pd.to_numeric(df["DIAGNOSIS"], errors="coerce")
df["DXAD"] = pd.to_numeric(df["DXAD"], errors="coerce")
df["DXDDUE"] = pd.to_numeric(df["DXDDUE"], errors="coerce")

# ============================================================
# 2. IDENTIFIER LES EVENEMENTS ALZHEIMER ET AUTRE DEMENCE
# ============================================================

adni1 = df["PHASE"].eq("ADNI1")

ad_conversion = (
    df["DIAGNOSIS"].eq(3)
    & (
        (adni1 & df["DXAD"].eq(1))
        | (~adni1 & df["DXDDUE"].eq(1))
    )
)

other_dementia = (
    df["DIAGNOSIS"].eq(3)
    & (~adni1)
    & df["DXDDUE"].eq(2)
)

ad_events = (
    df.loc[ad_conversion]
    .dropna(subset=["EXAMDATE"])
    .sort_values("EXAMDATE")
    .groupby("RID")
    .head(1)
    .copy()
)

other_events = (
    df.loc[other_dementia]
    .dropna(subset=["EXAMDATE"])
    .sort_values("EXAMDATE")
    .groupby("RID")
    .head(1)
    .copy()
)

# ============================================================
# 3. PARTICIPANTS AVEC LES DEUX TYPES D'EVENEMENTS
# ============================================================

overlap = set(ad_events["RID"]) & set(other_events["RID"])

print("=" * 75)
print("1. PARTICIPANTS AVEC LES DEUX TYPES D'EVENEMENTS")
print("=" * 75)
print("Nombre :", len(overlap))

for rid in sorted(overlap):
    ad = ad_events.loc[ad_events["RID"] == rid].iloc[0]
    other = other_events.loc[other_events["RID"] == rid].iloc[0]

    print(f"\nRID : {rid}")
    print(
        f"  Conversion Alzheimer : "
        f"{ad['EXAMDATE'].date()} | {ad['PHASE']} | "
        f"VISCODE2={ad['VISCODE2']}"
    )
    print(
        f"  Autre démence        : "
        f"{other['EXAMDATE'].date()} | {other['PHASE']} | "
        f"VISCODE2={other['VISCODE2']}"
    )

    if ad["EXAMDATE"] < other["EXAMDATE"]:
        print("  Premier événement : ALZHEIMER")
    elif other["EXAMDATE"] < ad["EXAMDATE"]:
        print("  Premier événement : AUTRE DEMENCE")
    else:
        print("  Premier événement : MEME DATE (ambigu)")

# ============================================================
# 4. EXAMINER LES DEMENCES ADNI1
# ============================================================

adni1_dementia = df.loc[
    adni1 & df["DIAGNOSIS"].eq(3)
].copy()

print("\n" + "=" * 75)
print("2. DEMENCES OBSERVEES DANS ADNI1")
print("=" * 75)

print("Nombre de visites :", len(adni1_dementia))
print("Participants uniques :", adni1_dementia["RID"].nunique())

print("\nRépartition de DXAD :")
print(
    adni1_dementia["DXAD"]
    .value_counts(dropna=False)
    .sort_index()
)

print("\nExemples de diagnostics ADNI1 :")
columns = [
    "RID", "PHASE", "VISCODE2", "EXAMDATE",
    "DIAGNOSIS", "DXAD"
]

print(
    adni1_dementia[columns]
    .sort_values(["RID", "EXAMDATE"])
    .to_string(index=False)
)

# ============================================================
# 5. RESUME DES DEMENCES ADNI1 NON CONFIRMEES ALZHEIMER
# ============================================================

not_confirmed = adni1_dementia.loc[
    ~adni1_dementia["DXAD"].eq(1)
]

print("\n" + "=" * 75)
print("3. DEMENCES ADNI1 SANS CONFIRMATION DXAD=1")
print("=" * 75)

print("Nombre de visites :", len(not_confirmed))
print("Participants uniques :", not_confirmed["RID"].nunique())

print("\nParticipants concernés :")
print(sorted(not_confirmed["RID"].dropna().unique()))

print("\nANALYSE TERMINEE")
