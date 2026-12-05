
from pathlib import Path

import nibabel as nib
import numpy as np
import matplotlib.pyplot as plt

# =====================================================
# 1. CHEMINS DU PROJET
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

NIFTI_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "nifti_test" / "130_S_2391_T1.nii.gz"
)

OUTPUT_PATH = (
    PROJECT_ROOT / "data" / "processed"
    / "nifti_test" / "130_S_2391_QC.png"
)

if not NIFTI_PATH.exists():
    raise FileNotFoundError(f"NIfTI introuvable : {NIFTI_PATH}")

# =====================================================
# 2. CHARGEMENT
# =====================================================

img = nib.load(str(NIFTI_PATH))
data = img.get_fdata(dtype=np.float32)

# Coupes centrales
x, y, z = [dim // 2 for dim in data.shape]

sagittal = data[x, :, :]
coronal = data[:, y, :]
axial = data[:, :, z]

# Contraste commun : percentiles pour limiter l'effet
# des valeurs extrêmes
vmin, vmax = np.percentile(data, [1, 99])

# =====================================================
# 3. AFFICHAGE
# =====================================================

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

views = [
    (sagittal.T, "Sagittale"),
    (coronal.T, "Coronale"),
    (axial.T, "Axiale"),
]

for ax, (slice_data, title) in zip(axes, views):
    ax.imshow(
        slice_data,
        cmap="gray",
        origin="lower",
        vmin=vmin,
        vmax=vmax,
        aspect="equal",
    )
    ax.set_title(title)
    ax.axis("off")

fig.suptitle("Contrôle visuel IRM T1 - 130_S_2391")
plt.tight_layout()

# =====================================================
# 4. SAUVEGARDE
# =====================================================

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

plt.savefig(OUTPUT_PATH, dpi=150, bbox_inches="tight")
plt.close()

print("Image de contrôle créée :")
print(OUTPUT_PATH)
print(f"Dimensions du volume : {data.shape}")
print(f"Contraste affiché : [{vmin:.2f}, {vmax:.2f}]")
