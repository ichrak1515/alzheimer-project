
import pandas as pd
from pathlib import Path

# ============================================================
# 1. CONFIGURATION DES CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = PROJECT_ROOT / "data" / "raw" / "adni_tables"

FILE_PATH = DATA_DIR / "757-ID_Subject_Cohort_Key_MRI_14Nov2026.csv"

if not FILE_PATH.exists():
    raise FileNotFoundError(f"Fichier introuvable : {FILE_PATH}")

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

df = pd.read_csv(FILE_PATH, low_memory=False)

required_cols = {"subject_id", "series_type", "image_date"}

missing_cols = required_cols - set(df.columns)

if missing_cols:
    raise ValueError(f"Colonnes manquantes : {missing_cols}")

# ============================================================
# 3. PARTICIPANTS A INSPECTER
# ============================================================

participants = [
    "002_S_0729",
    "002_S_1155",
    "002_S_1268",
]

cols = [
    "subject_id",
    "image_id",
    "image_date",
    "image_visit",
    "series_type",
    "series_description",
    "magnetic_field_strength",
    "acquisition_type",
    "slices_per_volume",
    "slice_thickness",
    "scanner_manufacturer",
    "scanner_model",
    "series_instance_uid",
    "loni_image",
]

# ============================================================
# 4. INSPECTION DES SERIES T1w
# ============================================================

for participant in participants:

    print("\n" + "=" * 85)
    print("PARTICIPANT :", participant)
    print("=" * 85)

    subset = df[
        (df["subject_id"].astype(str).str.strip() == participant)
        & (
            df["series_type"]
            .astype(str)
            .str.strip()
            .str.lower() == "t1w"
        )
    ].copy()

    subset["image_date"] = pd.to_datetime(
        subset["image_date"], errors="coerce"
    )

    subset = subset.sort_values("image_date")

    available_cols = [
        c for c in cols if c in subset.columns
    ]

    if subset.empty:
        print("Aucune série T1w trouvée pour ce participant.")
    else:
        print("Nombre de séries T1w :", len(subset))
        print(
            subset[available_cols].to_string(index=False)
        )

print("\nINSPECTION TERMINEE")
