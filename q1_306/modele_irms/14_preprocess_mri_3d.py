
from pathlib import Path
import numpy as np
import pandas as pd
import nibabel as nib

from nibabel.processing import resample_to_output
from scipy.ndimage import center_of_mass
from tqdm import tqdm


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

NIFTI_DIR = PROJECT_ROOT / "data" / "processed" / "nifti_306"

COHORT_CSV = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "resnet_cohort_audit.csv"
)

OUT_DIR = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "mri_3d_cache"
)

OUT_DIR.mkdir(parents=True, exist_ok=True)

TARGET_SPACING = (2.0, 2.0, 2.0)
TARGET_SHAPE = (96, 112, 96)


# =====================================================
# RECADRAGE / REMPLISSAGE SANS DEFORMATION
# =====================================================

def center_crop_pad(volume, target_shape):

    mask = volume > 0

    if not np.any(mask):
        raise ValueError("Volume vide")

    com = np.round(center_of_mass(mask)).astype(int)

    result = np.zeros(target_shape, dtype=np.float32)

    src = []
    dst = []

    for i in range(3):

        start = com[i] - target_shape[i] // 2
        end = start + target_shape[i]

        s0 = max(start, 0)
        s1 = min(end, volume.shape[i])

        d0 = s0 - start

        if s1 <= s0:
            raise ValueError("Recadrage vide")

        src.append(slice(s0, s1))
        dst.append(slice(d0, d0 + s1 - s0))

    result[tuple(dst)] = volume[tuple(src)]

    return result


# =====================================================
# PRETRAITEMENT IRM
# =====================================================

def preprocess_volume(path):

    img = nib.load(str(path))

    # Orientation canonique RAS
    img = nib.as_closest_canonical(img)

    # Rééchantillonnage isotrope à 2 mm
    img = resample_to_output(
        img,
        voxel_sizes=TARGET_SPACING,
        order=1
    )

    volume = img.get_fdata(dtype=np.float32)

    # Normalisation percentile 1-99
    mask = volume > 0

    if not np.any(mask):
        raise ValueError("Volume sans voxels non nuls")

    values = volume[mask]

    p1, p99 = np.percentile(values, [1, 99])

    if p99 <= p1:
        raise ValueError("Intensités invalides")

    volume = np.clip(volume, p1, p99)
    volume = (volume - p1) / (p99 - p1)

    volume[~mask] = 0

    # Recadrage/remplissage sans zoom
    volume = center_crop_pad(
        volume,
        TARGET_SHAPE
    )

    return volume.astype(np.float32)


# =====================================================
# EXECUTION
# =====================================================

def main():

    df = pd.read_csv(COHORT_CSV)
    df = df.drop_duplicates("PTID").reset_index(drop=True)

    print("Patients dans la cohorte :", len(df))

    records = []
    errors = []

    for _, row in tqdm(df.iterrows(), total=len(df)):

        ptid = row["PTID"]

        path = NIFTI_DIR / f"{ptid}_T1.nii.gz"

        if not path.exists():
            errors.append((ptid, "Fichier absent"))
            continue

        try:

            volume = preprocess_volume(path)

            output_path = OUT_DIR / f"{ptid}.npy"

            np.save(output_path, volume)

            records.append({
                "PTID": ptid,
                "target": row["target"],
                "cache_path": str(output_path),
                "shape": str(volume.shape),
                "min": float(volume.min()),
                "max": float(volume.max()),
                "mean": float(volume.mean()),
                "std": float(volume.std())
            })

        except Exception as e:

            errors.append((ptid, str(e)))

    # Audit
    results = pd.DataFrame(records)

    results.to_csv(
        OUT_DIR / "preprocessing_audit.csv",
        index=False
    )

    if errors:

        pd.DataFrame(
            errors,
            columns=["PTID", "error"]
        ).to_csv(
            OUT_DIR / "errors.csv",
            index=False
        )

    print("\n========== RÉSULTATS ==========")

    print("Volumes réussis :", len(records))
    print("Volumes en erreur :", len(errors))

    if len(results) > 0:

        print("Dimensions :", results["shape"].iloc[0])

        print("\nStatistiques des volumes :")

        print(
            results[["min", "max", "mean", "std"]].describe()
        )

    print("\nCache :", OUT_DIR)


if __name__ == "__main__":
    main()
