
"""
ADNI - ResNet18 ImageNet gelé
Extraction des caractéristiques IRM 2D
Classification sMCI (0) vs pMCI (1)
Validation croisée StratifiedKFold à 5 plis.

Expérience suivie avec MLflow.
"""

from pathlib import Path
import random
import json

import numpy as np
import pandas as pd
import nibabel as nib

from PIL import Image, ImageOps

import torch
import torch.nn as nn
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

import mlflow


# =====================================================
# 1. CONFIGURATION ET CHEMINS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COHORT_CSV = (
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
    / "resnet18_frozen_cv"
)

OUT.mkdir(parents=True, exist_ok=True)

# MLflow : base de données SQLite
MLFLOW_TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

MLFLOW_EXPERIMENT_NAME = "ADNI_ResNet18_Frozen_CV"

SEED = 42
IMAGE_SIZE = 224
N_SLICES = 24
CHUNK_SIZE = 8
NUM_WORKERS = 0
N_SPLITS = 5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================================
# 2. REPRODUCTIBILITE
# =====================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# =====================================================
# 3. PRETRAITEMENT IRM
# =====================================================

def resize_with_padding(pil_img, size=IMAGE_SIZE):

    pil_img = ImageOps.contain(
        pil_img,
        (size, size),
        method=Image.Resampling.BILINEAR
    )

    canvas = Image.new(
        "L",
        (size, size),
        color=0
    )

    left = (size - pil_img.width) // 2
    top = (size - pil_img.height) // 2

    canvas.paste(pil_img, (left, top))

    return canvas


def load_patient_slices(nifti_path):

    img = nib.load(str(nifti_path))
    img = nib.as_closest_canonical(img)

    volume = img.get_fdata(dtype=np.float32)

    if volume.ndim != 3:
        raise ValueError(
            f"Volume non 3D : {volume.shape}"
        )

    volume = np.nan_to_num(
        volume,
        nan=0.0,
        posinf=0.0,
        neginf=0.0
    )

    nonzero = volume[volume > 0]

    if nonzero.size < 100:
        raise ValueError("Volume presque vide")

    low, high = np.percentile(
        nonzero,
        [1, 99]
    )

    if high <= low:
        raise ValueError(
            "Plage d'intensité invalide"
        )

    volume = np.clip(volume, low, high)
    volume = (volume - low) / (high - low)
    volume = np.clip(volume, 0, 1)

    depth = volume.shape[2]

    if depth < 8:
        raise ValueError(
            f"Volume trop peu profond : {volume.shape}"
        )

    indices = np.linspace(
        int(depth * 0.20),
        int(depth * 0.80) - 1,
        N_SLICES
    ).round().astype(int)

    indices = np.clip(
        indices,
        0,
        depth - 1
    )

    mean = torch.tensor(
        [0.485, 0.456, 0.406]
    ).view(3, 1, 1)

    std = torch.tensor(
        [0.229, 0.224, 0.225]
    ).view(3, 1, 1)

    tensors = []

    for idx in indices:

        slice_2d = volume[:, :, idx]

        pixels = (
            slice_2d * 255
        ).astype(np.uint8)

        pil_img = Image.fromarray(
            pixels,
            mode="L"
        )

        pil_img = resize_with_padding(pil_img)

        arr = np.asarray(
            pil_img,
            dtype=np.float32
        ) / 255.0

        rgb = np.stack(
            [arr, arr, arr],
            axis=0
        )

        tensor = torch.from_numpy(rgb)

        tensor = (tensor - mean) / std

        tensors.append(tensor)

    return torch.stack(tensors)


# =====================================================
# 4. RESNET18 GELE
# =====================================================

def build_frozen_model():

    weights = ResNet18_Weights.DEFAULT

    model = resnet18(weights=weights)

    # Remplacer la couche de classification par l'identité.
    model.fc = nn.Identity()

    # Geler tous les paramètres.
    for parameter in model.parameters():
        parameter.requires_grad = False

    model = model.to(DEVICE)

    model.eval()

    return model


# =====================================================
# 5. EXTRACTION DES FEATURES
# =====================================================

def extract_patient_features(model, nifti_path):

    slices = load_patient_slices(nifti_path)

    features = []

    with torch.inference_mode():

        for start in range(0, N_SLICES, CHUNK_SIZE):

            batch = slices[
                start:start + CHUNK_SIZE
            ].to(DEVICE)

            batch_features = model(batch)

            features.append(
                batch_features.cpu()
            )

    # 24 coupes x 512 caractéristiques
    features = torch.cat(
        features,
        dim=0
    )

    # Moyenne des 24 coupes : 512 caractéristiques
    patient_features = features.mean(dim=0)

    return patient_features.numpy()


# =====================================================
# 6. EXPERIMENTATION
# =====================================================

def run_experiment():

    set_seed(SEED)

    print("Device :", DEVICE)

    if torch.cuda.is_available():
        print(
            "GPU :",
            torch.cuda.get_device_name(0)
        )

    if not COHORT_CSV.exists():
        raise FileNotFoundError(COHORT_CSV)

    if not NIFTI_DIR.exists():
        raise FileNotFoundError(NIFTI_DIR)

    # ---------------------------------------------
    # Chargement cohorte
    # ---------------------------------------------

    df = pd.read_csv(COHORT_CSV)

    required_columns = ["PTID", "target"]

    for col in required_columns:
        if col not in df.columns:
            raise ValueError(
                f"Colonne manquante : {col}"
            )

    df["PTID"] = (
        df["PTID"]
        .astype(str)
        .str.strip()
    )

    df["target"] = pd.to_numeric(
        df["target"],
        errors="coerce"
    )

    df = df[
        df["target"].isin([0, 1])
    ].copy()

    df = df.drop_duplicates(
        subset="PTID"
    )

    # ---------------------------------------------
    # Vérification des fichiers NIfTI
    # ---------------------------------------------

    valid_rows = []

    for _, row in df.iterrows():

        path = (
            NIFTI_DIR
            / f"{row['PTID']}_T1.nii.gz"
        )

        if path.exists():
            valid_rows.append(row)
        else:
            print(
                "NIfTI manquant :",
                row["PTID"]
            )

    df = pd.DataFrame(
        valid_rows
    ).reset_index(drop=True)

    print("\n========== COHORTE ==========")

    print("Patients :", len(df))

    print(
        "sMCI :",
        int((df["target"] == 0).sum())
    )

    print(
        "pMCI :",
        int((df["target"] == 1).sum())
    )

    if (
        len(df) < 30
        or df["target"].nunique() != 2
    ):
        raise ValueError(
            "Cohorte insuffisante"
        )

    # ---------------------------------------------
    # ResNet18 ImageNet gelé
    # ---------------------------------------------

    print(
        "\nChargement ResNet18 ImageNet gelé..."
    )

    model = build_frozen_model()

    # ---------------------------------------------
    # Extraction des caractéristiques
    # ---------------------------------------------

    print(
        "\nDébut extraction des caractéristiques..."
    )

    all_features = []
    successful_rows = []

    for i, row in df.iterrows():

        nifti_path = (
            NIFTI_DIR
            / f"{row['PTID']}_T1.nii.gz"
        )

        try:

            features = extract_patient_features(
                model,
                nifti_path
            )

            all_features.append(features)
            successful_rows.append(row)

        except Exception as e:

            print(
                f"Erreur pour {row['PTID']} : {e}"
            )

        if (
            (i + 1) % 10 == 0
            or i + 1 == len(df)
        ):

            print(
                f"Patients traités : {i + 1}/{len(df)}"
            )

    if len(all_features) < 30:
        raise ValueError(
            "Moins de 30 patients exploitables après extraction."
        )

    df = pd.DataFrame(
        successful_rows
    ).reset_index(drop=True)

    X = np.stack(all_features)

    y = df["target"].to_numpy(
        dtype=int
    )

    print("\nDimensions X :", X.shape)
    print("Dimensions y :", y.shape)

    if np.bincount(y, minlength=2).min() < N_SPLITS:
        raise ValueError(
            "Chaque classe doit contenir au moins "
            f"{N_SPLITS} patients pour la validation croisée."
        )

    # ---------------------------------------------
    # Sauvegarde des features
    # ---------------------------------------------

    np.save(
        OUT / "features_resnet18.npy",
        X
    )

    np.save(
        OUT / "labels.npy",
        y
    )

    df[
        ["PTID", "target"]
    ].to_csv(
        OUT / "features_metadata.csv",
        index=False
    )

    # ---------------------------------------------
    # Classification
    # ---------------------------------------------

    clf = make_pipeline(

        StandardScaler(),

        LogisticRegression(
            C=0.01,
            class_weight="balanced",
            max_iter=2000,
            random_state=SEED
        )
    )

    cv = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    print(
        "\n========== VALIDATION CROISEE =========="
    )

    results = cross_validate(
        clf,
        X,
        y,
        cv=cv,
        scoring={
            "auroc": "roc_auc",
            "accuracy": "accuracy"
        },
        return_train_score=True
    )

    aucs = results["test_auroc"]
    accuracies = results["test_accuracy"]

    train_aucs = results["train_auroc"]
    train_accuracies = results["train_accuracy"]

    print("\nAUROC par pli :")

    for i, auc in enumerate(
        aucs,
        start=1
    ):

        print(
            f"Fold {i}: {auc:.4f}"
        )

    print(
        "\nAUROC CV : "
        f"{aucs.mean():.4f} ± {aucs.std():.4f}"
    )

    print(
        "Accuracy CV : "
        f"{accuracies.mean():.4f} ± {accuracies.std():.4f}"
    )

    # ---------------------------------------------
    # Sauvegarde des résultats
    # ---------------------------------------------

    summary = {

        "n_patients": int(len(df)),

        "n_features": int(X.shape[1]),

        "n_slices": N_SLICES,

        "n_splits": N_SPLITS,

        "fold_auroc": aucs.tolist(),

        "mean_auroc": float(aucs.mean()),

        "std_auroc": float(aucs.std()),

        "fold_accuracy": accuracies.tolist(),

        "mean_accuracy": float(accuracies.mean()),

        "std_accuracy": float(accuracies.std()),

        "fold_train_auroc": train_aucs.tolist(),

        "mean_train_auroc": float(train_aucs.mean()),

        "fold_train_accuracy": train_accuracies.tolist(),

        "mean_train_accuracy": float(train_accuracies.mean()),

        "seed": SEED
    }

    with open(
        OUT / "cv_results.json",
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            summary,
            f,
            indent=4
        )

    # ---------------------------------------------
    # Métriques MLflow
    # ---------------------------------------------

    mlflow.log_metrics({

        "mean_auroc": float(aucs.mean()),

        "std_auroc": float(aucs.std()),

        "mean_accuracy": float(accuracies.mean()),

        "std_accuracy": float(accuracies.std()),

        "mean_train_auroc": float(train_aucs.mean()),

        "mean_train_accuracy": float(train_accuracies.mean()),

        "n_patients": float(len(df)),

        "n_features": float(X.shape[1])
    })

    for i in range(N_SPLITS):

        mlflow.log_metrics({

            f"fold_{i + 1}_auroc": float(aucs[i]),

            f"fold_{i + 1}_accuracy": float(accuracies[i])

        })

    # ---------------------------------------------
    # Enregistrement des artefacts MLflow
    # ---------------------------------------------

    mlflow.log_artifacts(
        str(OUT),
        artifact_path="resnet18_frozen_cv"
    )

    print(
        "\nRésultats enregistrés dans :",
        OUT
    )

    print(
        "\nExtraction et validation croisée terminées."
    )


# =====================================================
# 7. PROGRAMME PRINCIPAL + MLFLOW
# =====================================================

def main():

    mlflow.set_tracking_uri(
        MLFLOW_TRACKING_URI
    )

    mlflow.set_experiment(
        MLFLOW_EXPERIMENT_NAME
    )

    with mlflow.start_run(
        run_name="ResNet18_Frozen_ImageNet_CV5"
    ):

        mlflow.set_tag(
            "model",
            "ResNet18"
        )

        mlflow.set_tag(
            "feature_extractor",
            "ImageNet_Frozen"
        )

        mlflow.set_tag(
            "modality",
            "MRI_T1_2D"
        )

        mlflow.set_tag(
            "classifier",
            "LogisticRegression"
        )

        mlflow.set_tag(
            "task",
            "pMCI_vs_sMCI"
        )

        mlflow.set_tag(
            "validation",
            "StratifiedKFold_5"
        )

        mlflow.log_params({

            "seed": SEED,

            "image_size": IMAGE_SIZE,

            "n_slices": N_SLICES,

            "chunk_size": CHUNK_SIZE,

            "n_splits": N_SPLITS,

            "feature_dimension": 512,

            "resnet_weights": "ImageNet_DEFAULT",

            "backbone_frozen": True,

            "classifier": "LogisticRegression",

            "logistic_C": 0.01,

            "class_weight": "balanced",

            "max_iter": 2000,

            "scaler": "StandardScaler",

            "device": str(DEVICE)
        })

        print("\n========== MLFLOW ==========")

        print(
            "Experiment :",
            MLFLOW_EXPERIMENT_NAME
        )

        print(
            "Run ID :",
            mlflow.active_run().info.run_id
        )

        run_experiment()

    print("\n========== MLFLOW TERMINE ==========")


if __name__ == "__main__":
    main()
