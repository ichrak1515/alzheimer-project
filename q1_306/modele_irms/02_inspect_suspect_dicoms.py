
from pathlib import Path
import pydicom

# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Dossier DICOM des 306 participants
root = PROJECT_ROOT / "data" / "raw" / "dicom_306" / "ADNI"

if not root.exists():
    raise FileNotFoundError(f"Dossier DICOM introuvable : {root}")

# ============================================================
# 2. PARTICIPANTS SUSPECTS
# ============================================================

participants = [
    "130_S_2373",
    "130_S_2391",
    "305_S_6744",
    "305_S_6871",
]

tags = [
    "Modality",
    "SeriesDescription",
    "SOPClassUID",
    "Rows",
    "Columns",
    "NumberOfFrames",
    "ImageType",
    "SliceThickness",
    "SpacingBetweenSlices",
    "PixelSpacing",
    "ImageOrientationPatient",
    "InstanceNumber",
    "SamplesPerPixel",
    "BitsAllocated",
    "Manufacturer",
]

# ============================================================
# 3. INSPECTION DES FICHIERS DICOM
# ============================================================

for ptid in participants:

    folder = root / ptid

    if not folder.exists():
        print(f"\n[AVERTISSEMENT] Dossier introuvable : {ptid}")
        continue

    files = sorted(folder.rglob("*.dcm"))

    print("\n" + "=" * 65)
    print("PARTICIPANT :", ptid)
    print("FICHIERS DICOM :", len(files))
    print("=" * 65)

    for file in files:

        ds = pydicom.dcmread(
            str(file),
            stop_before_pixels=True
        )

        print("\nFichier :", file.name)

        for tag in tags:
            value = getattr(ds, tag, "Absent")
            print(f"{tag}: {value}")
