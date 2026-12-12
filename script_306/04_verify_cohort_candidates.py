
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
# 2. IDENTIFIER LES CINQ PARTICIPANTS
# =====================================================

baseline = df[
    df["VISCODE2"].astype(str).str.lower().eq("bl")
]

mci_bl = set(
    baseline.loc[baseline["DIAGNOSIS"] == 2, "RID"]
)

first = (
    df.dropna(subset=["RID", "EXAMDATE"])
    .sort_values("EXAMDATE")
    .drop_duplicates("RID", keep="first")
)

mci_first = set(
    first.loc[first["DIAGNOSIS"] == 2, "RID"]
)

extra_ids = sorted(mci_first - mci_bl)

print("=" * 75)
print("1. EXAMEN DES PARTICIPANTS MCI SUPPLEMENTAIRES")
print("=" * 75)

print("Nombre :", len(extra_ids))
print("RID :", extra_ids)

for rid in extra_ids:

    print(f"\n--- RID {rid} ---")

    person = df[df["RID"] == rid].sort_values("EXAMDATE")

    print(
        person[
            ["PHASE", "VISCODE", "VISCODE2",
             "EXAMDATE", "DIAGNOSIS",
             "DXMDUE", "DXDDUE", "DXAD"]
        ].to_string(index=False)
    )

# =====================================================
# 3. PARTICIPANTS ADNI4
# =====================================================

print("\n" + "=" * 75)
print("2. RATTACHEMENT DES PARTICIPANTS ADNI4")
print("=" * 75)

adni4 = df[df["PHASE"] == "ADNI4"].copy()

adni4_ids = set(adni4["RID"].dropna())

print("Participants ADNI4 :", len(adni4_ids))

print(
    "Présents aussi dans les phases antérieures :",
    len(adni4_ids & set(
        df.loc[df["PHASE"] != "ADNI4", "RID"].dropna()
    ))
)

print(
    "Absents des autres phases dans DXSUM :",
    len(adni4_ids - set(
        df.loc[df["PHASE"] != "ADNI4", "RID"].dropna()
    ))
)

print("\nRépartition des participants ADNI4 par phase antérieure :")

previous = df[
    (df["RID"].isin(adni4_ids))
    & (df["PHASE"] != "ADNI4")
]

print(
    previous.groupby("PHASE")["RID"].nunique()
)

# =====================================================
# 4. VERIFIER LES DIAGNOSTICS ADNI4
# =====================================================

print("\n" + "=" * 75)
print("3. DIAGNOSTICS ADNI4")
print("=" * 75)

print(
    pd.crosstab(
        adni4["VISCODE2"],
        adni4["DIAGNOSIS"],
        dropna=False
    ).tail(20)
)

# =====================================================
# 5. CONCLUSION
# =====================================================

print("\n" + "=" * 75)
print("VERIFICATION TERMINEE")
print("=" * 75)
