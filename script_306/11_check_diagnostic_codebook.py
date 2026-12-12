
from pathlib import Path
import pandas as pd

# ============================================================
# 1. CHARGEMENT DU DICTIONNAIRE
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

FILE = DATA_DIR / "DATADIC_14Nov2026.csv"

if not FILE.exists():
    raise FileNotFoundError(f"Fichier introuvable : {FILE}")

dic = pd.read_csv(FILE, low_memory=False)

print("=" * 75)
print("1. STRUCTURE DU DICTIONNAIRE")
print("=" * 75)
print("Colonnes :", dic.columns.tolist())
print("Nombre de lignes :", len(dic))

# ============================================================
# 2. RECHERCHE DES DEFINITIONS
# ============================================================

for variable in ["DXDDUE", "DXAD"]:
    print("\n" + "=" * 75)
    print(f"2. DEFINITION DE {variable}")
    print("=" * 75)

    mask = dic.astype(str).apply(
        lambda col: col.str.contains(
            rf"\b{variable}\b",
            case=False,
            regex=True,
            na=False
        )
    ).any(axis=1)

    results = dic.loc[mask]

    if results.empty:
        print("Aucune ligne trouvée.")
    else:
        print(results.to_string(index=False))

print("\nANALYSE TERMINEE")
