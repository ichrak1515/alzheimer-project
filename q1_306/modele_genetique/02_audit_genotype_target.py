
from pathlib import Path
import pandas as pd

# ============================================================
# CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

APOE_FILE = (
    PROJECT_ROOT
    / "data/raw/adni_tables_11Dec2026/"
    / "306-ID_Image_Cohort_APOERES_11Dec2026.csv"
)

COHORT_FILE = (
    PROJECT_ROOT
    / "data/processed/cohort_final_306.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "q1_306/modele_genetique/results/audit"
)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CHARGEMENT
# ============================================================

apoe = pd.read_csv(APOE_FILE)
cohort = pd.read_csv(COHORT_FILE)

print("=" * 65)
print("AUDIT DES GENOTYPES APOE SELON LA CIBLE")
print("=" * 65)

# Vérification des colonnes
required_apoe = ["PTID", "GENOTYPE"]
required_cohort = ["PTID", "target"]

for col in required_apoe:
    if col not in apoe.columns:
        raise ValueError(f"Colonne absente du fichier APOE : {col}")

for col in required_cohort:
    if col not in cohort.columns:
        raise ValueError(f"Colonne absente de la cohorte : {col}")

# ============================================================
# FUSION
# ============================================================

df = cohort[["PTID", "target"]].merge(
    apoe[["PTID", "GENOTYPE"]],
    on="PTID",
    how="left",
    validate="one_to_one"
)

if len(df) != 306:
    raise ValueError(f"Nombre de patients inattendu : {len(df)}")

# Normalisation des génotypes
df["GENOTYPE"] = df["GENOTYPE"].astype(str).str.strip()

expected_genotypes = {"2/3", "2/4", "3/3", "3/4", "4/4"}
observed_genotypes = set(df["GENOTYPE"].dropna().unique())

unexpected = observed_genotypes - expected_genotypes

if unexpected:
    raise ValueError(f"Génotypes inattendus : {unexpected}")

if df["GENOTYPE"].isna().any():
    raise ValueError("Des génotypes sont manquants après fusion.")

# ============================================================
# VARIABLE APOE4
# ============================================================

carrier_mapping = {
    "2/3": 0,
    "3/3": 0,
    "2/4": 1,
    "3/4": 1,
    "4/4": 1,
}

df["APOE4_CARRIER"] = df["GENOTYPE"].map(carrier_mapping)

# ============================================================
# DISTRIBUTIONS
# ============================================================

print("\n1. REPARTITION DES CLASSES")
print(df["target"].value_counts().sort_index())

print("\n2. REPARTITION DES GENOTYPES")
print(df["GENOTYPE"].value_counts())

print("\n3. GENOTYPES PAR CLASSE")
genotype_target = pd.crosstab(
    df["GENOTYPE"],
    df["target"],
    margins=True
)
print(genotype_target)

print("\n4. PORTEURS APOE4 PAR CLASSE")
carrier_target = pd.crosstab(
    df["APOE4_CARRIER"],
    df["target"],
    margins=True
)
print(carrier_target)

print("\n5. POURCENTAGES APOE4 PAR CLASSE")
carrier_percent = pd.crosstab(
    df["target"],
    df["APOE4_CARRIER"],
    normalize="index"
) * 100
print(carrier_percent.round(2))

print("\n6. TAUX DE PORTEURS APOE4")
for target_value, group in df.groupby("target"):
    rate = group["APOE4_CARRIER"].mean() * 100
    print(
        f"Target {target_value} : "
        f"{rate:.2f}% de porteurs APOE4 "
        f"({group['APOE4_CARRIER'].sum()}/{len(group)})"
    )

# ============================================================
# SAUVEGARDE
# ============================================================

df.to_csv(
    OUTPUT_DIR / "genetic_baseline_306.csv",
    index=False
)

genotype_target.to_csv(
    OUTPUT_DIR / "genotype_by_target.csv"
)

carrier_target.to_csv(
    OUTPUT_DIR / "apoe4_carrier_by_target.csv"
)

carrier_percent.to_csv(
    OUTPUT_DIR / "apoe4_carrier_percent_by_target.csv"
)

print("\nFichiers enregistrés dans :")
print(OUTPUT_DIR)

print("\n" + "=" * 65)
print("AUDIT TERMINE")
print("=" * 65)
