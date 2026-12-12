
from pathlib import Path
import nibabel as nib
import numpy as np
import json

# =====================================================
# 1. CHEMINS DU PROJET
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

NIFTI_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifti_test"
    / "130_S_2391_T1.nii.gz"
)

JSON_PATH = NIFTI_PATH.with_suffix("").with_suffix(".json")

# =====================================================
# 2. CHARGEMENT DU NIFTI
# =====================================================

print("=" * 60)
print("VERIFICATION DU VOLUME NIFTI")
print("=" * 60)

if not NIFTI_PATH.exists():
    raise FileNotFoundError(f"NIfTI introuvable : {NIFTI_PATH}")

img = nib.load(str(NIFTI_PATH))

# Dimensions
shape = img.shape

# Résolution spatiale
voxel_spacing = img.header.get_zooms()

# Orientation
orientation = nib.aff2axcodes(img.affine)

# Affine
affine = img.affine

# Type de données
data_type = img.get_data_dtype()

# Charger les pixels
data = img.get_fdata(dtype=np.float32)

# Statistiques
minimum = float(np.min(data))
maximum = float(np.max(data))
mean = float(np.mean(data))
std = float(np.std(data))

# Vérification des valeurs
finite_ratio = float(np.isfinite(data).mean())

# =====================================================
# 3. AFFICHAGE
# =====================================================

print(f"\nFichier : {NIFTI_PATH.name}")
print(f"Dimensions : {shape}")
print(f"Résolution spatiale (mm) : {voxel_spacing}")
print(f"Orientation : {orientation}")
print(f"Type de données : {data_type}")

print("\n--- Matrice affine ---")
print(affine)

print("\n--- Statistiques des voxels ---")
print(f"Minimum : {minimum}")
print(f"Maximum : {maximum}")
print(f"Moyenne : {mean:.3f}")
print(f"Ecart-type : {std:.3f}")
print(f"Valeurs finies : {finite_ratio * 100:.2f}%")

# =====================================================
# 4. METADONNEES JSON
# =====================================================

if JSON_PATH.exists():
    with open(JSON_PATH, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    print("\n--- Métadonnées JSON ---")

    for key in [
        "SeriesDescription",
        "Manufacturer",
        "MagneticFieldStrength",
        "RepetitionTime",
        "EchoTime",
        "FlipAngle",
        "SliceThickness",
        "ImageType",
    ]:
        print(f"{key} : {metadata.get(key, 'Absent')}")
else:
    print("\nFichier JSON absent.")

# =====================================================
# 5. CONTROLE AUTOMATIQUE
# =====================================================

checks = {
    "Volume 3D": len(shape) == 3,
    "Dimensions non nulles": all(x > 0 for x in shape[:3]),
    "Résolution positive": all(x > 0 for x in voxel_spacing[:3]),
    "Valeurs finies": finite_ratio == 1.0,
    "Intensité non constante": std > 0,
}

print("\n--- Résultat des contrôles ---")

for name, result in checks.items():
    print(f"{name} : {'OK' if result else 'ECHEC'}")

if all(checks.values()):
    print("\nRESULTAT : CONTROLES TECHNIQUES REUSSIS")
else:
    print("\nRESULTAT : VERIFICATION SUPPLEMENTAIRE NECESSAIRE")
