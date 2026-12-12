
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "processed"
ADNI_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

COHORT_FILE = DATA_DIR / "cohort_labels_24_36_48_months.csv"

DXSUM_FILE = ADNI_DIR / "757-ID_Subject_Cohort_DXSUM_14Nov2026.csv"

OUTPUT_DIR = DATA_DIR
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

if not COHORT_FILE.exists():
    raise FileNotFoundError(f"Fichier cohorte introuvable : {COHORT_FILE}")

if not DXSUM_FILE.exists():
    raise FileNotFoundError(f"Fichier DXSUM introuvable : {DXSUM_FILE}")

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

cohort = pd.read_csv(COHORT_FILE)
dxsum = pd.read_csv(DXSUM_FILE, low_memory=False)

# ============================================================
# 3. VERIFICATION DES COLONNES
# ============================================================

required = {"RID", "PTID"}

if not required.issubset(dxsum.columns):
    raise ValueError(
        "Colonnes RID ou PTID absentes de DXSUM. "
        f"Colonnes disponibles : {list(dxsum.columns)}"
    )

if "RID" not in cohort.columns:
    raise ValueError("La colonne RID est absente du fichier cohorte.")

# ============================================================
# 4. EXTRACTION DE LA CORRESPONDANCE RID - PTID
# ============================================================

mapping = dxsum[["RID", "PTID"]].dropna().copy()

mapping["RID"] = pd.to_numeric(
    mapping["RID"], errors="coerce"
)

mapping = mapping.dropna(subset=["RID"])
mapping["RID"] = mapping["RID"].astype(int)

mapping["PTID"] = mapping["PTID"].astype(str).str.strip()

# Éliminer les PTID vides
mapping = mapping[mapping["PTID"] != ""]

mapping = mapping.drop_duplicates()

# ============================================================
# 5. VERIFICATION DE L'UNICITE RID - PTID
# ============================================================

counts = mapping.groupby("RID")["PTID"].nunique()
ambiguous = counts[counts > 1]

if len(ambiguous) > 0:
    print("RID ayant plusieurs PTID :")
    print(ambiguous)

    raise ValueError(
        f"{len(ambiguous)} RID ont plusieurs PTID. "
        "Vérification nécessaire."
    )

mapping = mapping.drop_duplicates(subset="RID")

# ============================================================
# 6. RECUPERATION DES PTID DE LA COHORTE
# ============================================================

cohort["RID"] = pd.to_numeric(
    cohort["RID"], errors="coerce"
)

if cohort["RID"].isna().any():
    raise ValueError(
        f"{cohort['RID'].isna().sum()} RID manquants ou invalides "
        "dans le fichier cohorte."
    )

cohort["RID"] = cohort["RID"].astype(int)

result = (
    cohort[["RID"]]
    .drop_duplicates()
    .merge(mapping, on="RID", how="left", indicator=True)
)

missing = result[result["_merge"] != "both"]

# ============================================================
# 7. CONTROLE DE LA CONVERSION
# ============================================================

print("=" * 60)
print("CONVERSION RID -> PTID")
print("=" * 60)

print("RID dans la cohorte :", len(result))
print("PTID retrouvés :", result["PTID"].notna().sum())
print("RID sans correspondance :", len(missing))

if len(missing) > 0:
    print("\nRID non retrouvés :")
    print(missing[["RID"]].to_string(index=False))

    raise ValueError(
        "Conversion incomplète. Aucun fichier final créé."
    )

# ============================================================
# 8. SAUVEGARDE DE LA CORRESPONDANCE
# ============================================================

result[["RID", "PTID"]].to_csv(
    OUTPUT_DIR / "cohort_RID_PTID_mapping.csv",
    index=False
)

# ============================================================
# 9. CREATION DE LA LISTE PTID POUR ADNI
# ============================================================

ptids = (
    result["PTID"]
    .drop_duplicates()
    .sort_values()
)

(OUTPUT_DIR / "cohort_PTID_ARC.txt").write_text(
    ",".join(ptids),
    encoding="utf-8"
)

# ============================================================
# 10. AFFICHAGE DU RESUME
# ============================================================

print("\nNombre de PTID uniques :", len(ptids))

print("\nExemples de PTID :")
print(ptids.head(10).to_string(index=False))

print("\nFichiers créés :")
print(OUTPUT_DIR / "cohort_RID_PTID_mapping.csv")
print(OUTPUT_DIR / "cohort_PTID_ARC.txt")
