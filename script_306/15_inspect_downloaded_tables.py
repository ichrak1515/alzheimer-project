
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

if not DATA_DIR.exists():
    raise FileNotFoundError(
        f"Dossier des tables ADNI introuvable : {DATA_DIR}"
    )

# ============================================================
# 2. INSPECTION DES TABLES ADNI
# ============================================================

print("=" * 75)
print("INSPECTION DES TABLES ADNI - COHORTE 757 PARTICIPANTS")
print("=" * 75)

files = sorted(DATA_DIR.glob("*.csv"))

print(f"\nNombre de fichiers CSV : {len(files)}")

if not files:
    raise FileNotFoundError(
        f"Aucun fichier CSV trouvé dans : {DATA_DIR}"
    )

for file in files:

    if file.name.startswith("DATADIC"):
        continue

    print("\n" + "=" * 75)
    print("TABLE :", file.name)
    print("=" * 75)

    try:
        df = pd.read_csv(file, low_memory=False)

        print("Nombre de lignes :", len(df))
        print("Nombre de colonnes :", len(df.columns))

        # Identification des colonnes importantes
        print("\nColonnes disponibles :")
        print(list(df.columns))

        # Nombre de participants
        rid_col = next(
            (c for c in ["RID", "RID.x", "RID_y"] if c in df.columns),
            None
        )

        if rid_col:
            print("\nParticipants uniques :", df[rid_col].nunique())
            print("RID manquants :", df[rid_col].isna().sum())

        # Informations sur les visites
        if "VISCODE2" in df.columns:

            print("\nRépartition des visites :")
            print(
                df["VISCODE2"]
                .value_counts(dropna=False)
                .head(15)
            )

            baseline = df[df["VISCODE2"] == "bl"]

            print("\nLignes baseline :", len(baseline))

            if rid_col:
                print(
                    "Participants avec baseline :",
                    baseline[rid_col].nunique()
                )

        # Dates
        if "EXAMDATE" in df.columns:

            print("\nDates manquantes :", df["EXAMDATE"].isna().sum())
            print("Première date :", df["EXAMDATE"].min())
            print("Dernière date :", df["EXAMDATE"].max())

    except Exception as e:
        print("ERREUR DE LECTURE :", e)

# ============================================================
# 3. FIN
# ============================================================

print("\n" + "=" * 75)
print("INSPECTION TERMINEE")
print("=" * 75)
