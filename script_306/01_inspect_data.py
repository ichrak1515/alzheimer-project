
from pathlib import Path
import pandas as pd

# =====================================================
# 1. CHEMINS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

print("=" * 80)
print("INSPECTION INITIALE DES DONNEES ADNI")
print("=" * 80)

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dossier introuvable : {DATA_DIR}"
    )

# =====================================================
# 2. IDENTIFIER LES FICHIERS CSV
# =====================================================

files = sorted(DATA_DIR.glob("*.csv"))

print("\n1. FICHIERS CSV DISPONIBLES")
print("-" * 80)

print("Nombre de fichiers :", len(files))

for file in files:
    size_mb = file.stat().st_size / (1024 * 1024)
    print(f"{file.name} | {size_mb:.2f} MB")

if not files:
    raise FileNotFoundError("Aucun fichier CSV trouvé.")

# =====================================================
# 3. INSPECTER LES STRUCTURES DES TABLES
# =====================================================

print("\n2. STRUCTURE DES TABLES")
print("-" * 80)

for file in files:

    if file.name.upper().startswith("DATADIC"):
        continue

    print(f"\nTABLE : {file.name}")

    sample = pd.read_csv(file, nrows=5)

    print("Colonnes :", len(sample.columns))
    print("Noms des colonnes :")
    print(list(sample.columns))

# =====================================================
# 4. ANALYSER LA TABLE DES DIAGNOSTICS
# =====================================================

diagnosis_files = [
    file for file in files
    if "DXSUM" in file.name.upper()
]

if not diagnosis_files:
    raise FileNotFoundError(
        "La table DXSUM est introuvable."
    )

diagnosis_file = diagnosis_files[0]

print("\n\n3. ANALYSE DE LA TABLE DXSUM")
print("-" * 80)

df = pd.read_csv(diagnosis_file, low_memory=False)

print("Nombre de lignes :", len(df))
print("Nombre de colonnes :", len(df.columns))

# =====================================================
# 5. IDENTIFIANTS ET PHASES
# =====================================================

if "RID" in df.columns:
    print(
        "\nNombre de participants uniques :",
        df["RID"].nunique()
    )

if "PHASE" in df.columns:
    print("\nRépartition par phase :")
    print(df["PHASE"].value_counts(dropna=False))

# =====================================================
# 6. DIAGNOSTICS
# =====================================================

for col in ["DIAGNOSIS", "DXAD", "DXDDUE", "DXMDUE"]:
    if col in df.columns:
        print(f"\nValeurs de {col} :")
        print(df[col].value_counts(dropna=False).sort_index())

# =====================================================
# 7. VISITES ET DATES
# =====================================================

for col in ["VISCODE", "VISCODE2"]:
    if col in df.columns:
        print(f"\nValeurs de {col} :")
        print(df[col].value_counts(dropna=False).head(20))

if "EXAMDATE" in df.columns:
    dates = pd.to_datetime(
        df["EXAMDATE"],
        errors="coerce"
    )

    print("\nPremière date :", dates.min())
    print("Dernière date :", dates.max())
    print("Dates manquantes :", dates.isna().sum())

# =====================================================
# 8. CONCLUSION
# =====================================================

print("\n" + "=" * 80)
print("INSPECTION TERMINEE")
print("=" * 80)
