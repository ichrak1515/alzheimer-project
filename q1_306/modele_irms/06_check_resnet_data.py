
from pathlib import Path
import pandas as pd
import nibabel as nib

# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COHORT = PROJECT_ROOT / "data" / "processed" / "cohort_final_306.csv"
NIFTI_DIR = PROJECT_ROOT / "data" / "processed" / "nifti_306"

if not COHORT.exists():
    raise FileNotFoundError(f"Cohorte introuvable : {COHORT}")

if not NIFTI_DIR.exists():
    raise FileNotFoundError(f"Dossier NIfTI introuvable : {NIFTI_DIR}")

# ============================================================
# 2. CHARGEMENT DE LA COHORTE
# ============================================================

df = pd.read_csv(COHORT)

print("\n========== COHORTE ADNI ==========")
print("Nombre de participants :", len(df))
print("Colonnes :", df.columns.tolist())

if "PTID" not in df.columns or "target" not in df.columns:
    raise ValueError("Colonnes PTID ou target absentes.")

df["PTID"] = df["PTID"].astype(str).str.strip()
df["target"] = pd.to_numeric(df["target"], errors="coerce")

print("\nRépartition des labels :")
print(df["target"].value_counts(dropna=False).sort_index())

# ============================================================
# 3. VERIFICATION DES FICHIERS NIFTI
# ============================================================

print("\n========== VERIFICATION NIFTI ==========")

available = []
missing = []
invalid = []

for ptid in df["PTID"]:
    path = NIFTI_DIR / f"{ptid}_T1.nii.gz"

    if not path.exists():
        missing.append(ptid)
        continue

    try:
        img = nib.load(str(path))
        shape = img.shape

        if len(shape) != 3:
            invalid.append((ptid, shape))
            continue

        available.append(ptid)

    except Exception as e:
        invalid.append((ptid, str(e)))

print("IRM disponibles :", len(available))
print("IRM manquantes :", len(missing))
print("IRM invalides :", len(invalid))

# ============================================================
# 4. CONSTRUCTION DE LA COHORTE UTILISABLE
# ============================================================

print("\n========== COHORTE UTILISABLE ==========")

usable = df[
    df["PTID"].isin(available)
    & df["target"].isin([0, 1])
].copy()

print("Participants utilisables :", len(usable))
print("pMCI :", int((usable["target"] == 1).sum()))
print("sMCI :", int((usable["target"] == 0).sum()))

if missing:
    print("\nParticipants sans IRM :")
    print(missing[:20])

if invalid:
    print("\nIRM invalides :")
    print(invalid[:20])

# ============================================================
# 5. EXPORT DU RAPPORT
# ============================================================

output = (
    PROJECT_ROOT / "data" / "processed"
    / "resnet_cohort_audit.csv"
)

output.parent.mkdir(parents=True, exist_ok=True)

usable.to_csv(output, index=False)

print("\nRapport sauvegardé :", output)
print("\nVERIFICATION TERMINEE")
