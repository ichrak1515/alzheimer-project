
from pathlib import Path
import csv
import subprocess
import nibabel as nib
import pydicom

# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COHORT = PROJECT_ROOT / "data" / "processed" / "cohort_final_306.csv"

DICOM_ROOT = (
    PROJECT_ROOT / "data" / "raw" / "dicom_306" / "ADNI"
)

DCM2NIIX = Path(
    r"C:\Users\user\Downloads\dcm2niix_win\dcm2niix.exe"
)

OUTPUT = PROJECT_ROOT / "data" / "processed" / "nifti_306"

REPORT = (
    PROJECT_ROOT / "data" / "processed"
    / "conversion_qc_306.csv"
)

# Vérification des chemins
for path in [COHORT, DICOM_ROOT, DCM2NIIX]:
    if not path.exists():
        raise FileNotFoundError(f"Chemin introuvable : {path}")

OUTPUT.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. CONVERSION DES DICOM EN NIFTI
# ============================================================

results = []

with open(COHORT, newline="", encoding="utf-8-sig") as f:
    subjects = list(csv.DictReader(f))

for index, row in enumerate(subjects, start=1):

    ptid = row["PTID"].strip()
    subject_dir = DICOM_ROOT / ptid

    print(f"\n[{index}/{len(subjects)}] {ptid}")

    try:
        dicom_files = list(subject_dir.rglob("*.dcm"))

        if not dicom_files:
            raise FileNotFoundError("Aucun DICOM trouvé")

        ds = pydicom.dcmread(
            str(dicom_files[0]),
            stop_before_pixels=True
        )

        description = str(
            getattr(ds, "SeriesDescription", "")
        )

        modality = str(getattr(ds, "Modality", ""))

        if "localizer" in description.lower():
            results.append({
                "PTID": ptid,
                "Status": "EXCLUDED_LOCALIZER",
                "Description": description,
                "NIfTI": "",
                "Dimensions": "",
                "VoxelSpacing": "",
                "Message": "Acquisition de repérage"
            })
            print("  EXCLU : Localizer")
            continue

        if modality != "MR":
            raise ValueError(f"Modalité inattendue : {modality}")

        command = [
            str(DCM2NIIX),
            "-z", "y",
            "-f", f"{ptid}_T1",
            "-o", str(OUTPUT),
            str(subject_dir)
        ]

        process = subprocess.run(
            command,
            capture_output=True,
            text=True
        )

        nii_path = OUTPUT / f"{ptid}_T1.nii.gz"

        if process.returncode != 0:
            raise RuntimeError(process.stderr[-1000:])

        if not nii_path.exists():
            raise FileNotFoundError("Fichier NIfTI non généré")

        img = nib.load(str(nii_path))
        shape = img.shape
        spacing = img.header.get_zooms()[:3]
        orientation = nib.aff2axcodes(img.affine)

        if len(shape) != 3 or min(shape) <= 1:
            raise ValueError(f"Dimensions inattendues : {shape}")

        if not all(x > 0 for x in spacing):
            raise ValueError(f"Résolution invalide : {spacing}")

        results.append({
            "PTID": ptid,
            "Status": "SUCCESS",
            "Description": description,
            "NIfTI": str(nii_path),
            "Dimensions": str(shape),
            "VoxelSpacing": str(spacing),
            "Message": f"Orientation {orientation}"
        })

        print(f"  OK : {shape} | {orientation}")

    except Exception as e:
        results.append({
            "PTID": ptid,
            "Status": "ERROR",
            "Description": "",
            "NIfTI": "",
            "Dimensions": "",
            "VoxelSpacing": "",
            "Message": str(e)
        })
        print("  ERREUR :", e)

# ============================================================
# 3. RAPPORT FINAL
# ============================================================

with open(REPORT, "w", newline="", encoding="utf-8-sig") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "PTID", "Status", "Description",
            "NIfTI", "Dimensions", "VoxelSpacing",
            "Message"
        ]
    )
    writer.writeheader()
    writer.writerows(results)

success = sum(r["Status"] == "SUCCESS" for r in results)
excluded = sum(r["Status"] == "EXCLUDED_LOCALIZER" for r in results)
errors = sum(r["Status"] == "ERROR" for r in results)

print("\n" + "=" * 55)
print("CONVERSION TERMINEE")
print("=" * 55)
print("Participants :", len(subjects))
print("Conversions réussies :", success)
print("Localizers exclus :", excluded)
print("Erreurs :", errors)
print("Rapport :", REPORT)
print("NIfTI :", OUTPUT)
