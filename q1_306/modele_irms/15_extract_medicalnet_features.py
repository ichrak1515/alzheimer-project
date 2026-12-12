
from pathlib import Path
import gc
import numpy as np
import pandas as pd
import torch
from monai.networks.nets import resnet18
from tqdm import tqdm


# =====================================================
# CONFIGURATION
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = (
    PROJECT_ROOT / "data" / "processed" / "mri_3d_cache"
)

COHORT_CSV = (
    PROJECT_ROOT / "data" / "processed" / "resnet_cohort_audit.csv"
)

OUT_DIR = (
    PROJECT_ROOT / "outputs" / "medicalnet_3d_frozen_v2"
)
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 1


torch.manual_seed(SEED)
np.random.seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device :", DEVICE)

if torch.cuda.is_available():
    print("GPU :", torch.cuda.get_device_name(0))

# =====================================================
# COHORTE
# =====================================================

df = pd.read_csv(COHORT_CSV)
df = df.drop_duplicates("PTID").reset_index(drop=True)

print("\n========== COHORTE ==========")
print("Patients :", len(df))
print("sMCI :", int((df["target"] == 0).sum()))
print("pMCI :", int((df["target"] == 1).sum()))

valid_rows = []

for _, row in df.iterrows():
    path = CACHE_DIR / f"{row['PTID']}.npy"

    if path.exists():
        valid_rows.append(row)
    else:
        print("Volume absent :", row["PTID"])

df = pd.DataFrame(valid_rows).reset_index(drop=True)

if len(df) == 0:
    raise RuntimeError("Aucun volume disponible.")

print("Patients avec volume :", len(df))

# =====================================================
# CHARGEMENT MEDICALNET RESNET18 3D
# =====================================================

print("\nChargement MedicalNet ResNet18 3D...")

model = resnet18(
    pretrained=True,
    spatial_dims=3,
    n_input_channels=1,
    feed_forward=False,
    shortcut_type="A",
    bias_downsample=True,
)

model = model.to(DEVICE).eval()

for param in model.parameters():
    param.requires_grad = False

print("Modèle chargé.")
print("Poids conv1 :", tuple(model.conv1.weight.shape))

# Vérification des poids préentraînés
print("\nVérification des poids MedicalNet...")

rnd = resnet18(
    pretrained=False,
    spatial_dims=3,
    n_input_channels=1,
    feed_forward=False,
    shortcut_type="A",
    bias_downsample=True
)

identical = torch.equal(
    model.conv1.weight.detach().cpu(),
    rnd.conv1.weight.detach().cpu()
)

print("conv1 identiques au hasard :", identical)

if identical:
    raise RuntimeError(
        "Les poids préentraînés semblent ne pas avoir été chargés."
    )

del rnd

# =====================================================
# EXTRACTION
# =====================================================

all_features = []
metadata = []

with torch.inference_mode():

    for start in tqdm(range(0, len(df), BATCH_SIZE)):

        batch_rows = df.iloc[start:start + BATCH_SIZE]

        volumes = []

        for _, row in batch_rows.iterrows():

            path = CACHE_DIR / f"{row['PTID']}.npy"

            volume = np.load(path).astype(np.float32)

            if volume.shape != (96, 112, 96):
                raise ValueError(
                    f"Dimensions incorrectes : {row['PTID']} "
                    f"{volume.shape}"
                )

            # Z-score sur les voxels non nuls
            mask = volume > 0

            if not np.any(mask):
                raise ValueError(
                    f"Volume vide : {row['PTID']}"
                )

            mean = volume[mask].mean()
            std = volume[mask].std()

            volume = np.where(
                mask,
                (volume - mean) / (std + 1e-6),
                0
            ).astype(np.float32)

            volumes.append(volume)

        x = np.stack(volumes, axis=0)
        x = torch.from_numpy(x).unsqueeze(1).to(DEVICE)

        # Extraction directe : [B, 512]
        patient_features = model(x)

        if patient_features.shape != (len(batch_rows), 512):
            raise ValueError(
                f"Sortie inattendue : {patient_features.shape}"
            )

        patient_features = patient_features.cpu().numpy()

        if not np.isfinite(patient_features).all():
            raise ValueError("Caractéristiques non finies détectées.")

        all_features.append(patient_features)

        for _, row in batch_rows.iterrows():

            item = {
                "PTID": row["PTID"],
                "target": int(row["target"])
            }

            if "label" in df.columns:
                item["label"] = row["label"]

            metadata.append(item)

        del x, volumes, patient_features

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

# =====================================================
# SAUVEGARDE
# =====================================================

X = np.concatenate(all_features, axis=0)

y = np.array(
    [item["target"] for item in metadata],
    dtype=np.int64
)

metadata_df = pd.DataFrame(metadata)

np.save(OUT_DIR / "features_medicalnet.npy", X)
np.save(OUT_DIR / "labels.npy", y)

metadata_df.to_csv(
    OUT_DIR / "features_metadata.csv",
    index=False
)

print("\n========== EXTRACTION TERMINÉE ==========")
print("Dimensions X :", X.shape)
print("Dimensions y :", y.shape)
print("sMCI :", int((y == 0).sum()))
print("pMCI :", int((y == 1).sum()))
print("Valeurs non finies :", int((~np.isfinite(X)).sum()))

print("\nRésultats enregistrés dans :")
print(OUT_DIR)

del model
gc.collect()

if torch.cuda.is_available():
    torch.cuda.empty_cache()
