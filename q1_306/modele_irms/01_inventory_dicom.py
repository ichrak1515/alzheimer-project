
from pathlib import Path
import csv
import pydicom

# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

# Racine : Alzheimer_Projet
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dossier contenant les 306 participants DICOM
ROOT = PROJECT_ROOT / "data" / "raw" / "dicom_306" / "ADNI"

# Fichier CSV de sortie
OUTPUT = PROJECT_ROOT / "data" / "processed" / "dicom_inventory_306.csv"

# Vérification du dossier DICOM
if not ROOT.exists():
    raise FileNotFoundError(f"Dossier DICOM introuvable : {ROOT}")

OUTPUT.parent.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. INVENTAIRE DICOM
# ============================================================

results = []

participants = sorted(
    [p for p in ROOT.iterdir() if p.is_dir()]
)

print(f"Participants détectés : {len(participants)}")

for index, participant in enumerate(participants, start=1):

    dicom_files = list(participant.rglob("*.dcm"))

    if not dicom_files:
        print(f"[AVERTISSEMENT] Aucun DICOM : {participant.name}")
        continue

    try:
        ds = pydicom.dcmread(
            str(dicom_files[0]),
            stop_before_pixels=True
        )

        results.append({
            "PTID": participant.name,
            "DICOM_Count": len(dicom_files),
            "Modality": getattr(ds, "Modality", ""),
            "SeriesDescription": getattr(ds, "SeriesDescription", ""),
            "SeriesInstanceUID": getattr(ds, "SeriesInstanceUID", ""),
            "Rows": getattr(ds, "Rows", ""),
            "Columns": getattr(ds, "Columns", ""),
            "SliceThickness": getattr(ds, "SliceThickness", ""),
            "ImageOrientationPatient": str(
                getattr(ds, "ImageOrientationPatient", "")
            ),
            "StudyDate": getattr(ds, "StudyDate", ""),
            "Manufacturer": getattr(ds, "Manufacturer", "")
        })

    except Exception as e:
        print(f"[ERREUR] {participant.name} : {e}")

    if index % 25 == 0:
        print(f"Progression : {index}/{len(participants)}")

# ============================================================
# 3. EXPORT CSV
# ============================================================

if results:
    with OUTPUT.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=results[0].keys()
        )
        writer.writeheader()
        writer.writerows(results)

print("\nInventaire terminé.")
print(f"Participants analysés : {len(results)}")
print(f"Fichier créé : {OUTPUT}")
