
from pathlib import Path
import pandas as pd
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt

# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "resnet_cohort_audit.csv"
)

NIFTI_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "nifti_306"
)

OUT = (
    PROJECT_ROOT
    / "outputs"
    / "mri_visual_audit"
)

OUT.mkdir(parents=True, exist_ok=True)

if not CSV.exists():
    raise FileNotFoundError(f"Cohorte introuvable : {CSV}")

if not NIFTI_DIR.exists():
    raise FileNotFoundError(f"Dossier NIfTI introuvable : {NIFTI_DIR}")

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

df = pd.read_csv(CSV)

required_columns = ["PTID", "target", "label"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    raise ValueError(
        f"Colonnes manquantes dans la cohorte : {missing_columns}"
    )

df = df.drop_duplicates(subset="PTID").copy()

print("\n========== COHORTE ==========")
print("Nombre de participants :", len(df))
print("\nDistribution des classes :")
print(df["label"].value_counts(dropna=False))

# ============================================================
# 3. SELECTION DES PATIENTS
# ============================================================

selected = []

for label in [0, 1]:

    subset = df[df["target"] == label].copy()

    # Priorité aux deux champs magnétiques
    if "field_strength" in subset.columns:

        for strength in [1.5, 3.0]:

            group = subset[
                pd.to_numeric(
                    subset["field_strength"],
                    errors="coerce"
                ) == strength
            ]

            for _, row in group.head(2).iterrows():
                selected.append(row.to_dict())

    # Compléter jusqu'à 3 patients par classe
    existing = [
        row["PTID"]
        for row in selected
        if row["target"] == label
    ]

    if len(existing) < 3:

        remaining = subset[
            ~subset["PTID"].isin(existing)
        ]

        for _, row in remaining.head(3 - len(existing)).iterrows():
            selected.append(row.to_dict())

# Maximum 3 patients par classe
final_selection = []

for label in [0, 1]:

    group = [
        row for row in selected
        if row["target"] == label
    ]

    final_selection.extend(group[:3])

# ============================================================
# 4. AFFICHAGE DE LA SELECTION
# ============================================================

print("\n========== PATIENTS SELECTIONNES ==========")

for row in final_selection:

    print(
        row["PTID"],
        "| label =", row["label"],
        "| scanner =", row.get("field_strength", "Inconnu")
    )

print("\nNombre de patients sélectionnés :", len(final_selection))

# ============================================================
# 5. VISUALISATION DES VOLUMES NIFTI
# ============================================================

for row in final_selection:

    ptid = row["PTID"]

    path = NIFTI_DIR / f"{ptid}_T1.nii.gz"

    print(f"\nTraitement : {ptid}")

    if not path.exists():
        print("Fichier absent :", path)
        continue

    try:

        img = nib.load(str(path))
        img = nib.as_closest_canonical(img)

        volume = img.get_fdata(dtype=np.float32)
        volume = np.nan_to_num(volume)

        if volume.ndim != 3:
            print("Volume non 3D :", volume.shape)
            continue

        nonzero = volume[volume > 0]

        if len(nonzero) == 0:
            print("Volume vide :", ptid)
            continue

        # Normalisation robuste des intensités
        low, high = np.percentile(nonzero, [1, 99])

        if high <= low:
            print("Intensités invalides :", ptid)
            continue

        volume = np.clip(volume, low, high)
        volume = (volume - low) / (high - low)

        # Sélection de 24 coupes axiales
        depth = volume.shape[2]

        indices = np.linspace(
            int(depth * 0.20),
            int(depth * 0.80) - 1,
            24
        ).round().astype(int)

        # Grille 4 x 6
        fig, axes = plt.subplots(
            4,
            6,
            figsize=(15, 11)
        )

        for i, ax in enumerate(axes.flat):

            idx = indices[i]

            # Même orientation que le script ResNet18
            slice_2d = volume[:, :, idx]

            ax.imshow(
                np.rot90(slice_2d),
                cmap="gray",
                vmin=0,
                vmax=1
            )

            ax.set_title(f"Slice {i+1} | Z={idx}")
            ax.axis("off")

        field_strength = row.get(
            "field_strength",
            "Inconnu"
        )

        fig.suptitle(
            f"{ptid} | {row['label']} | "
            f"Scanner {field_strength}T | "
            f"Shape {volume.shape}",
            fontsize=13
        )

        plt.tight_layout()

        output_file = OUT / f"{ptid}_slices.png"

        plt.savefig(
            output_file,
            dpi=120,
            bbox_inches="tight"
        )

        plt.close(fig)

        print("Image sauvegardée :", output_file)

    except Exception as e:

        print(f"Erreur pour {ptid} : {e}")

print("\n========== VISUALISATION TERMINEE ==========")
print("Résultats disponibles dans :", OUT)
