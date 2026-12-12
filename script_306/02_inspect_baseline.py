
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

for col in ["DIAGNOSIS", "DXMCI", "DXMDUE"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

df["EXAMDATE"] = pd.to_datetime(
    df["EXAMDATE"], errors="coerce"
)

# =====================================================
# 2. EXTRACTION DES VISITES BASELINE
# =====================================================

baseline = df[
    df["VISCODE2"].astype(str).str.lower().eq("bl")
].copy()

print("=" * 75)
print("ANALYSE DES PARTICIPANTS A LA BASELINE")
print("=" * 75)

print("\n1. NOMBRE DE LIGNES BASELINE")
print("Nombre de lignes :", len(baseline))
print("RID uniques :", baseline["RID"].nunique())

print(
    "Participants ayant plusieurs lignes baseline :",
    baseline["RID"].value_counts().gt(1).sum()
)

# =====================================================
# 3. REPARTITION DES DIAGNOSTICS PAR PHASE
# =====================================================

print("\n2. DIAGNOSTICS A LA BASELINE PAR PHASE")
print("-" * 75)

print(
    pd.crosstab(
        baseline["PHASE"],
        baseline["DIAGNOSIS"],
        margins=True,
        dropna=False
    )
)

# =====================================================
# 4. VERIFICATION DE DXMCI
# =====================================================

print("\n3. DXMCI A LA BASELINE PAR PHASE")
print("-" * 75)

print(
    pd.crosstab(
        baseline["PHASE"],
        baseline["DXMCI"],
        margins=True,
        dropna=False
    )
)

# =====================================================
# 5. ETIOLOGIE DU MCI A LA BASELINE
# =====================================================

print("\n4. DXMDUE A LA BASELINE PAR PHASE")
print("-" * 75)

print(
    pd.crosstab(
        baseline["PHASE"],
        baseline["DXMDUE"],
        margins=True,
        dropna=False
    )
)

# =====================================================
# 6. COMPARAISON DES CRITERES MCI
# =====================================================

print("\n5. COMPARAISON DES CRITERES MCI")
print("-" * 75)

for phase in sorted(baseline["PHASE"].dropna().unique()):

    subset = baseline[baseline["PHASE"] == phase]

    mci_diagnosis = subset[
        subset["DIAGNOSIS"] == 2
    ]["RID"].nunique()

    mci_flag = subset[
        subset["DXMCI"] == 1
    ]["RID"].nunique()

    print(f"\n{phase}")
    print("MCI selon DIAGNOSIS == 2 :", mci_diagnosis)
    print("MCI selon DXMCI == 1 :", mci_flag)

# =====================================================
# 7. PREMIERE VISITE CHRONOLOGIQUE
# =====================================================

print("\n6. PREMIERE OBSERVATION CHRONOLOGIQUE")
print("-" * 75)

first_visit = (
    df.dropna(subset=["EXAMDATE"])
    .sort_values("EXAMDATE")
    .drop_duplicates("RID", keep="first")
)

print("Participants :", first_visit["RID"].nunique())

print("\nDiagnostics de la première observation :")
print(first_visit["DIAGNOSIS"].value_counts(dropna=False))

print("\nPremière observation MCI selon DIAGNOSIS == 2 :")
print(
    first_visit[
        first_visit["DIAGNOSIS"] == 2
    ]["RID"].nunique()
)

# =====================================================
# 8. FIN
# =====================================================

print("\n" + "=" * 75)
print("ANALYSE BASELINE TERMINEE")
print("=" * 75)
