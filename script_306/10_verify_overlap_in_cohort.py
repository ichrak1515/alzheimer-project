
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CHARGEMENT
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
# 2. COHORTE : MCI A LA VISITE BASELINE
# ============================================================

baseline = df.loc[
    df["VISCODE2"].astype(str).str.lower().eq("bl")
    & df["DIAGNOSIS"].eq(2),
    ["RID", "EXAMDATE"]
].copy()

baseline = baseline.dropna(subset=["EXAMDATE"])
baseline = baseline.drop_duplicates("RID")
baseline = baseline.rename(columns={"EXAMDATE": "BASELINE_DATE"})

cohort_ids = set(baseline["RID"])

print("=" * 75)
print("1. COHORTE MCI BASELINE")
print("=" * 75)
print("Participants :", len(cohort_ids))

# ============================================================
# 3. IDENTIFIER LES DEUX TYPES D'EVENEMENTS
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

ad_events = df.loc[ad_conversion].copy()
other_events = df.loc[other_dementia].copy()

# ============================================================
# 4. PREMIER EVENEMENT DATE PAR PARTICIPANT
# ============================================================

ad_events = (
    ad_events.dropna(subset=["EXAMDATE"])
    .sort_values(["RID", "EXAMDATE"])
    .groupby("RID")
    .head(1)
    .copy()
)

other_events = (
    other_events.dropna(subset=["EXAMDATE"])
    .sort_values(["RID", "EXAMDATE"])
    .groupby("RID")
    .head(1)
    .copy()
)

ad_by_rid = ad_events.set_index("RID")
other_by_rid = other_events.set_index("RID")

overlap_all = set(ad_by_rid.index) & set(other_by_rid.index)
overlap_cohort = overlap_all & cohort_ids

print("\n" + "=" * 75)
print("2. COMPARAISON DES CHEVAUCHEMENTS")
print("=" * 75)
print("Deux événements dans tout DXSUM :", len(overlap_all))
print("Deux événements dans notre cohorte MCI :", len(overlap_cohort))

# ============================================================
# 5. DETAIL DES PARTICIPANTS QUI APPARTIENNENT A LA COHORTE
# ============================================================

print("\n" + "=" * 75)
print("3. DETAIL DES CAS DANS NOTRE COHORTE")
print("=" * 75)

baseline_by_rid = baseline.set_index("RID")["BASELINE_DATE"]

for rid in sorted(overlap_cohort):
    base_date = baseline_by_rid.loc[rid]
    ad = ad_by_rid.loc[rid]
    other = other_by_rid.loc[rid]

    ad_months = (ad["EXAMDATE"] - base_date).days / 30.4375
    other_months = (other["EXAMDATE"] - base_date).days / 30.4375

    print(f"\nRID : {rid}")
    print(f"  Baseline : {base_date.date()}")

    print(
        f"  Alzheimer : {ad['EXAMDATE'].date()} "
        f"| {ad['PHASE']} | {ad['VISCODE2']} "
        f"| {ad_months:.1f} mois après baseline"
    )

    print(
        f"  Autre démence : {other['EXAMDATE'].date()} "
        f"| {other['PHASE']} | {other['VISCODE2']} "
        f"| {other_months:.1f} mois après baseline"
    )

    if ad_months < 0 and other_months < 0:
        conclusion = "Les deux événements sont avant la baseline"
    elif ad_months < 0:
        conclusion = "Conversion Alzheimer avant la baseline"
    elif other_months < 0:
        conclusion = "Autre démence avant la baseline"
    elif ad_months < other_months:
        conclusion = "Alzheimer en premier après la baseline"
    elif other_months < ad_months:
        conclusion = "Autre démence en premier après la baseline"
    else:
        conclusion = "Les deux événements à la même date"

    print("  Conclusion :", conclusion)

# ============================================================
# 6. RESUME
# ============================================================

print("\n" + "=" * 75)
print("4. RESUME")
print("=" * 75)
print("Chevauchements hors cohorte :", len(overlap_all - cohort_ids))
print("Chevauchements dans la cohorte :", len(overlap_cohort))
print("\nANALYSE TERMINEE")
