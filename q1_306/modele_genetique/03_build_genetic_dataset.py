
from pathlib import Path
import pandas as pd

# ============================================================
# CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

APOE_FILE = (
    PROJECT_ROOT
    / "data/raw/adni_tables_11Dec2026"
    / "306-ID_Image_Cohort_APOERES_11Dec2026.csv"
)

COHORT_FILE = (
    PROJECT_ROOT
    / "data/processed/cohort_final_306.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "q1_306/modele_genetique/results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = OUTPUT_DIR / "genetic_dataset_306.csv"

# ============================================================
# CHARGEMENT
# ============================================================

print("=" * 65)
print("CONSTRUCTION DU DATASET GENETIQUE APOE")
print("=" * 65)

apoe = pd.read_csv(APOE_FILE)
cohort = pd.read_csv(COHORT_FILE)

# Vérification des colonnes nécessaires
required_apoe = ["PTID", "GENOTYPE"]
required_cohort = ["PTID", "target"]

for col in required_apoe:
    if col not in apoe.columns:
        raise ValueError(f"Colonne absente dans APOERES : {col}")

for col in required_cohort:
    if col not in cohort.columns:
        raise ValueError(f"Colonne absente dans la cohorte : {col}")

# ============================================================
# PREPARATION
# ============================================================

apoe = apoe[["PTID", "GENOTYPE"]].copy()
cohort = cohort[["PTID", "target"]].copy()

apoe["PTID"] = apoe["PTID"].astype(str).str.strip()
cohort["PTID"] = cohort["PTID"].astype(str).str.strip()

apoe["GENOTYPE"] = apoe["GENOTYPE"].astype(str).str.strip()

# Vérifier les génotypes observés
valid_genotypes = {"2/3", "2/4", "3/3", "3/4", "4/4"}

observed = set(apoe["GENOTYPE"].dropna().unique())
unexpected = observed - valid_genotypes

if unexpected:
    raise ValueError(f"Génotypes inattendus : {unexpected}")

# Vérifier les identifiants
if apoe["PTID"].duplicated().any():
    raise ValueError("Doublons PTID dans APOERES.")

if cohort["PTID"].duplicated().any():
    raise ValueError("Doublons PTID dans la cohorte.")

if apoe["GENOTYPE"].isna().any():
    raise ValueError("Des génotypes sont manquants.")

# ============================================================
# VARIABLES GENETIQUES
# ============================================================

def count_allele(genotype, allele):
    alleles = genotype.split("/")
    return alleles.count(str(allele))

apoe["APOE4_DOSE"] = apoe["GENOTYPE"].apply(
    lambda g: count_allele(g, 4)
)

apoe["APOE4_CARRIER"] = (
    apoe["APOE4_DOSE"] > 0
).astype(int)

# ============================================================
# FUSION AVEC LA COHORTE
# ============================================================

dataset = cohort.merge(
    apoe,
    on="PTID",
    how="left",
    validate="one_to_one",
    indicator=True
)

missing = dataset["_merge"] != "both"

if missing.any():
    missing_ids = dataset.loc[missing, "PTID"].tolist()
    raise ValueError(
        f"Patients sans données APOE : {missing_ids}"
    )

dataset = dataset.drop(columns="_merge")

dataset = dataset[
    ["PTID", "target", "GENOTYPE",
     "APOE4_DOSE", "APOE4_CARRIER"]
]

# ============================================================
# CONTROLES
# ============================================================

print("\n1. DIMENSIONS")
print("Dataset :", dataset.shape)
print("Patients uniques :", dataset["PTID"].nunique())

print("\n2. REPARTITION DES CLASSES")
print(dataset["target"].value_counts().sort_index())

print("\n3. REPARTITION DES GENOTYPES")
print(dataset["GENOTYPE"].value_counts())

print("\n4. DOSE APOE4")
print(dataset["APOE4_DOSE"].value_counts().sort_index())

print("\n5. PORTEURS APOE4")
print(dataset["APOE4_CARRIER"].value_counts())

print("\n6. GENOTYPES PAR CLASSE")
print(pd.crosstab(
    dataset["GENOTYPE"],
    dataset["target"],
    margins=True
))

print("\n7. VALEURS MANQUANTES")
print(dataset.isna().sum())

# Vérification finale
assert len(dataset) == 306
assert dataset["PTID"].nunique() == 306
assert dataset["target"].notna().all()
assert dataset["GENOTYPE"].notna().all()
assert dataset["APOE4_DOSE"].between(0, 2).all()

# ============================================================
# SAUVEGARDE
# ============================================================

dataset.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("DATASET GENETIQUE CONSTRUIT AVEC SUCCES")
print("=" * 65)
print(f"Fichier : {OUTPUT_FILE}")
