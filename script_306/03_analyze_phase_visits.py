
from pathlib import Path
import pandas as pd

# =====================================================
# 1. CHARGEMENT
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

FILE = DATA_DIR / "Fully_Processed_FDG_PET_DXSUM_14Nov2026.csv"

if not FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {FILE}")

df = pd.read_csv(FILE, low_memory=False)

df["EXAMDATE"] = pd.to_datetime(
    df["EXAMDATE"], errors="coerce"
)

df["DIAGNOSIS"] = pd.to_numeric(
    df["DIAGNOSIS"], errors="coerce"
)

# =====================================================
# 2. REPARTITION DES VISITES PAR PHASE
# =====================================================

print("=" * 75)
print("1. REPARTITION DES VISITES PAR PHASE")
print("=" * 75)

for phase in sorted(df["PHASE"].dropna().unique()):

    subset = df[df["PHASE"] == phase]

    print(f"\n--- {phase} ---")
    print("Nombre de lignes :", len(subset))
    print("Participants uniques :", subset["RID"].nunique())

    print("\nVISCODE2 :")
    print(
        subset["VISCODE2"]
        .value_counts(dropna=False)
        .head(20)
    )

# =====================================================
# 3. EXAMINER ADNI4
# =====================================================

print("\n" + "=" * 75)
print("2. ANALYSE DETAILLEE ADNI4")
print("=" * 75)

adni4 = df[df["PHASE"] == "ADNI4"].copy()

print("Nombre de lignes :", len(adni4))
print("RID uniques :", adni4["RID"].nunique())

print("\nDiagnostics ADNI4 :")
print(adni4["DIAGNOSIS"].value_counts(dropna=False))

print("\nVisites ADNI4 :")
print(
    adni4[
        ["RID", "VISCODE", "VISCODE2", "EXAMDATE", "DIAGNOSIS"]
    ].sort_values(["RID", "EXAMDATE"]).head(30).to_string(index=False)
)

# =====================================================
# 4. PREMIERE VISITE CHRONOLOGIQUE PAR PARTICIPANT
# =====================================================

print("\n" + "=" * 75)
print("3. PREMIERE VISITE CHRONOLOGIQUE")
print("=" * 75)

first = (
    df.dropna(subset=["RID", "EXAMDATE"])
    .sort_values("EXAMDATE")
    .drop_duplicates("RID", keep="first")
    .copy()
)

print("Participants :", first["RID"].nunique())

print("\nPremière visite par phase :")
print(
    first.groupby("PHASE")["RID"]
    .nunique()
)

print("\nDiagnostics de première visite par phase :")
print(
    pd.crosstab(
        first["PHASE"],
        first["DIAGNOSIS"],
        margins=True,
        dropna=False
    )
)

# =====================================================
# 5. COMPARER BL ET PREMIERE VISITE
# =====================================================

print("\n" + "=" * 75)
print("4. COMPARAISON BL ET PREMIERE VISITE")
print("=" * 75)

bl = df[
    df["VISCODE2"].astype(str).str.lower().eq("bl")
].drop_duplicates("RID")

mci_bl = set(bl.loc[bl["DIAGNOSIS"] == 2, "RID"])

mci_first = set(
    first.loc[first["DIAGNOSIS"] == 2, "RID"]
)

extra = mci_first - mci_bl

print("MCI avec VISCODE2 = bl :", len(mci_bl))
print("MCI à la première visite :", len(mci_first))
print("MCI supplémentaires :", len(extra))

print("\nDétails des participants supplémentaires :")

extra_rows = first[first["RID"].isin(extra)]

print(
    extra_rows[
        ["RID", "PHASE", "VISCODE", "VISCODE2",
         "EXAMDATE", "DIAGNOSIS"]
    ].sort_values("EXAMDATE").to_string(index=False)
)

print("\n" + "=" * 75)
print("ANALYSE TERMINEE")
print("=" * 75)
