"""
ADNI - ResNet18 2D avec Transfer Learning ImageNet
Classification pMCI (target=1) vs sMCI (target=0).

- Split patient-level stratifié : 70% train, 15% validation, 15% test.
- 24 coupes axiales centrales par patient.
- Entraînement patient-level : moyenne des logits des coupes.
- Compatible avec un GPU de 4 Go : 8 coupes par patient pendant le train.
- Les images originales NIfTI ne sont jamais modifiées.
"""

from pathlib import Path
import copy
import json
import random
import warnings
import mlflow
import numpy as np
import pandas as pd
import nibabel as nib
from PIL import Image, ImageOps
from torchvision import transforms

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision.models import resnet18, ResNet18_Weights

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    classification_report, roc_curve, precision_recall_curve
)
import matplotlib.pyplot as plt


# -------------------- CONFIGURATION --------------------


PROJECT_ROOT = Path(__file__).resolve().parents[2]

COHORT_CSV = (
    PROJECT_ROOT / "data" / "processed" / "resnet_cohort_audit.csv"
)

NIFTI_DIR = (
    PROJECT_ROOT / "data" / "processed" / "nifti_306"
)

OUT = (
    PROJECT_ROOT / "outputs" / "resnet18_2d_augmented"
)


SEED = 42
IMAGE_SIZE = 224
N_SLICES = 24
TRAIN_SLICES = 8           # Limite la mémoire GPU
BATCH_PATIENTS = 1         # Un patient = un exemple d'entraînement
EPOCHS = 20
PATIENCE = 5
NUM_WORKERS = 0            # Recommandé sous Windows
LR_BACKBONE = 1e-5
LR_HEAD = 1e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

GEOMETRIC_AUGMENTATION_PROB = 0.8
INTENSITY_AUGMENTATION_PROB = 0.8
NOISE_PROB = 0.25
MLFLOW_TRACKING_URI = f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
MLFLOW_EXPERIMENT_NAME = "ADNI_ResNet18_2D"
def generate_patient_augmentation():
    apply_geometry = random.random() < GEOMETRIC_AUGMENTATION_PROB
    apply_intensity = random.random() < INTENSITY_AUGMENTATION_PROB

    return {
        "geometry": apply_geometry,
        "angle": random.uniform(-7, 7),
        "translate_x": random.uniform(-0.05, 0.05),
        "translate_y": random.uniform(-0.05, 0.05),
        "scale": random.uniform(0.95, 1.05),
        "intensity": apply_intensity,
        "brightness": random.uniform(0.90, 1.10),
        "contrast": random.uniform(0.90, 1.10),
        "noise": random.random() < NOISE_PROB,
    }


def apply_patient_augmentation(pil_img, params):
    if params["geometry"]:
        pil_img = transforms.functional.affine(
            pil_img,
            angle=params["angle"],
            translate=[
                int(params["translate_x"] * IMAGE_SIZE),
                int(params["translate_y"] * IMAGE_SIZE)
            ],
            scale=params["scale"],
            shear=0,
            interpolation=transforms.InterpolationMode.BILINEAR,
            fill=0
        )

    if params["intensity"]:
        pil_img = transforms.functional.adjust_brightness(
            pil_img, params["brightness"]
        )
        pil_img = transforms.functional.adjust_contrast(
            pil_img, params["contrast"]
        )

    return pil_img


# -------------------- REPRODUCTIBILITÉ --------------------

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# -------------------- PRÉTRAITEMENT IRM --------------------

def resize_with_padding(pil_img, size=IMAGE_SIZE):
    """Redimensionne sans déformer, puis complète au format carré."""
    pil_img = ImageOps.contain(
        pil_img,
        (size, size),
        method=Image.Resampling.BILINEAR
    )

    canvas = Image.new("L", (size, size), color=0)
    left = (size - pil_img.width) // 2
    top = (size - pil_img.height) // 2
    canvas.paste(pil_img, (left, top))
    return canvas



def load_patient_slices(
    nifti_path,
    n_slices=N_SLICES,
    training=False
):
    """
    Charge un volume 3D et applique une augmentation cohérente
    sur toutes les coupes d'un même patient.
    """

    img = nib.load(str(nifti_path))
    img = nib.as_closest_canonical(img)
    volume = img.get_fdata(dtype=np.float32)

    if volume.ndim != 3:
        raise ValueError(f"Volume non 3D : {volume.shape}")

    volume = np.nan_to_num(
        volume, nan=0.0, posinf=0.0, neginf=0.0
    )

    nonzero = volume[volume > 0]

    if nonzero.size < 100:
        raise ValueError("Volume presque vide ou intensités invalides")

    low, high = np.percentile(nonzero, [1, 99])

    if high <= low:
        raise ValueError("Plage d'intensité invalide")

    volume = np.clip(volume, low, high)
    volume = (volume - low) / (high - low)
    volume = np.clip(volume, 0, 1)

    depth = volume.shape[2]

    if depth < 8:
        raise ValueError(f"Volume trop peu profond : {volume.shape}")

    indices = np.linspace(
        int(depth * 0.20),
        int(depth * 0.80) - 1,
        n_slices
    ).round().astype(int)

    indices = np.clip(indices, 0, depth - 1)

    # Générer une seule configuration pour ce patient.
    aug_params = (
        generate_patient_augmentation()
        if training else None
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

        pixels = (slice_2d * 255).astype(np.uint8)
        pil_img = Image.fromarray(pixels, mode="L")

        # Redimensionnement sans déformation.
        pil_img = resize_with_padding(pil_img, IMAGE_SIZE)

        # Même transformation géométrique et d'intensité
        # pour toutes les coupes du patient.
        if training:
            pil_img = apply_patient_augmentation(
                pil_img, aug_params
            )

        arr = np.asarray(
            pil_img, dtype=np.float32
        ) / 255.0

        # Bruit uniquement sur Train.
        if training and aug_params["noise"]:
            noise = np.random.normal(
                0.0, 0.015, arr.shape
            ).astype(np.float32)

            arr = np.clip(arr + noise, 0.0, 1.0)

        rgb = np.stack([arr, arr, arr], axis=0)

        tensor = torch.from_numpy(rgb)
        tensor = (tensor - mean) / std

        tensors.append(tensor)

    return torch.stack(tensors)



class ADNIPatientDataset(Dataset):
    def __init__(self, dataframe, training=False):
        self.df = dataframe.reset_index(drop=True)
        self.training = training

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        path = NIFTI_DIR / f"{row['PTID']}_T1.nii.gz"
        slices = load_patient_slices(path, training=self.training)

        if self.training:
            chosen = np.sort(
                np.random.choice(len(slices), TRAIN_SLICES, replace=False)
            )
            slices = slices[chosen]

        label = torch.tensor(float(row["target"]), dtype=torch.float32)
        return slices, label, str(row["PTID"])


# -------------------- MODÈLE --------------------

def build_model():
    weights = ResNet18_Weights.DEFAULT
    model = resnet18(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, 1)
    return model.to(DEVICE)


def patient_logits(model, slices, chunk_size=8):
    """
    Calcule les logits des coupes par petits lots puis fait leur moyenne.
    La sortie correspond à un seul patient.
    """
    logits = []
    for start in range(0, slices.shape[0], chunk_size):
        batch = slices[start:start + chunk_size].to(DEVICE)
        logits.append(model(batch).squeeze(1))
    return torch.cat(logits).mean().view(1)


# -------------------- ÉVALUATION --------------------

def evaluate(model, loader, criterion=None, training=False):
    model.train(training)

    losses = []
    y_true, y_prob, ptids = [], [], []

    context = torch.enable_grad() if training else torch.no_grad()
    with context:
        for slices, labels, ids in loader:
            # Le DataLoader contient un patient par batch.
            slices = slices[0]
            label = labels.to(DEVICE)

            if training:
                model.zero_grad(set_to_none=True)

            logit = patient_logits(model, slices)
            loss = criterion(logit, label) if criterion else None

            if training:
                loss.backward()
                # L'optimiseur est appliqué par l'appelant.
                raise RuntimeError(
                    "Le mode training d'evaluate n'est pas utilisé. "
                    "Utiliser train_one_epoch."
                )

            if loss is not None:
                losses.append(loss.item())

            prob = torch.sigmoid(logit).item()
            y_true.append(int(label.item()))
            y_prob.append(prob)
            ptids.append(ids[0])

    return {
        "loss": float(np.mean(losses)) if losses else None,
        "y_true": np.asarray(y_true),
        "y_prob": np.asarray(y_prob),
        "ptids": ptids,
    }


def train_one_epoch(model, loader, optimizer, criterion):
    model.train()
    losses = []

    for slices, labels, _ in loader:
        slices = slices[0]  # [nombre_de_coupes, 3, 224, 224]
        label = labels.to(DEVICE)

        optimizer.zero_grad(set_to_none=True)
        logit = patient_logits(model, slices)
        loss = criterion(logit, label)
        loss.backward()
        optimizer.step()

        losses.append(loss.item())

    return float(np.mean(losses))


def compute_metrics(y_true, y_prob):
    y_pred = (y_prob >= 0.5).astype(int)
    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "sensitivity_recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if (tn + fp) else None,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "auroc": float(roc_auc_score(y_true, y_prob))
            if len(np.unique(y_true)) == 2 else None,
        "auprc": float(average_precision_score(y_true, y_prob))
            if len(np.unique(y_true)) == 2 else None,
        "confusion_matrix_tn_fp_fn_tp": [int(tn), int(fp), int(fn), int(tp)],
    }


def log_metrics_to_mlflow(metrics, prefix, step=None):
    """Enregistre dans MLflow les métriques numériques disponibles."""
    for name, value in metrics.items():
        if isinstance(value, (int, float, np.integer, np.floating)):
            if value is not None and np.isfinite(value):
                mlflow.log_metric(
                    f"{prefix}_{name}",
                    float(value),
                    step=step
                )


# -------------------- PROGRAMME PRINCIPAL --------------------

def run_training():
    set_seed(SEED)
    OUT.mkdir(parents=True, exist_ok=True)
    if not COHORT_CSV.exists():
       raise FileNotFoundError(f"Cohorte introuvable : {COHORT_CSV}")

    if not NIFTI_DIR.exists():
       raise FileNotFoundError(f"Dossier NIfTI introuvable : {NIFTI_DIR}")

    print("Device :", DEVICE)
    if torch.cuda.is_available():
        print("GPU :", torch.cuda.get_device_name(0))

    if not COHORT_CSV.exists():
        raise FileNotFoundError(f"Cohorte introuvable : {COHORT_CSV}")

    df = pd.read_csv(COHORT_CSV)
    df["PTID"] = df["PTID"].astype(str).str.strip()
    df["target"] = pd.to_numeric(df["target"], errors="coerce")
    df = df[df["target"].isin([0, 1])].copy()

    # Vérification de chaque NIfTI avant le split.
    valid_rows = []
    for _, row in df.iterrows():
        path = NIFTI_DIR / f"{row['PTID']}_T1.nii.gz"
        if path.exists():
            valid_rows.append(row)

    df = pd.DataFrame(valid_rows).drop_duplicates("PTID").reset_index(drop=True)

    if len(df) < 30 or df["target"].nunique() != 2:
        raise ValueError("Cohorte insuffisante ou une classe est absente.")

    print("\nCohorte utilisable :", len(df))
    print("sMCI (0) :", int((df.target == 0).sum()))
    print("pMCI (1) :", int((df.target == 1).sum()))

    # Split patient-level stratifié : 70 / 15 / 15.
    train_df, temp_df = train_test_split(
        df, test_size=0.30, random_state=SEED, stratify=df["target"]
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.50, random_state=SEED, stratify=temp_df["target"]
    )

    train_df = train_df.copy()
    val_df = val_df.copy()
    test_df = test_df.copy()

    train_df["split"] = "train"
    val_df["split"] = "validation"
    test_df["split"] = "test"

    splits = pd.concat([train_df, val_df, test_df], ignore_index=True)
    splits.to_csv(OUT / "patient_splits.csv", index=False)

    print("\nRépartition des patients :")
    for name, part in [("Train", train_df), ("Validation", val_df), ("Test", test_df)]:
        print(
            f"{name}: {len(part)} patients | "
            f"sMCI={(part.target == 0).sum()} | pMCI={(part.target == 1).sum()}"
        )

    # Contrôle anti-fuite.
    assert set(train_df.PTID).isdisjoint(set(val_df.PTID))
    assert set(train_df.PTID).isdisjoint(set(test_df.PTID))
    assert set(val_df.PTID).isdisjoint(set(test_df.PTID))

    train_loader = DataLoader(
        ADNIPatientDataset(train_df, training=True),
        batch_size=BATCH_PATIENTS, shuffle=True, num_workers=NUM_WORKERS
    )
    val_loader = DataLoader(
        ADNIPatientDataset(val_df, training=False),
        batch_size=1, shuffle=False, num_workers=NUM_WORKERS
    )
    test_loader = DataLoader(
        ADNIPatientDataset(test_df, training=False),
        batch_size=1, shuffle=False, num_workers=NUM_WORKERS
    )

    model = build_model()

    n_pos = int((train_df.target == 1).sum())
    n_neg = int((train_df.target == 0).sum())

    mlflow.log_params({
        "seed": SEED,
        "image_size": IMAGE_SIZE,
        "n_slices": N_SLICES,
        "train_slices": TRAIN_SLICES,
        "batch_patients": BATCH_PATIENTS,
        "epochs_max": EPOCHS,
        "patience": PATIENCE,
        "num_workers": NUM_WORKERS,
        "lr_backbone": LR_BACKBONE,
        "lr_head": LR_HEAD,
        "optimizer": "AdamW",
        "weight_decay": 1e-4,
        "loss": "BCEWithLogitsLoss",
        "pos_weight": n_neg / max(n_pos, 1),
        "train_patients": len(train_df),
        "validation_patients": len(val_df),
        "test_patients": len(test_df),
        "train_sMCI": n_neg,
        "train_pMCI": n_pos,
        "device": str(DEVICE),
    })

    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], device=DEVICE)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        [
            {"params": model.fc.parameters(), "lr": LR_HEAD},
            {
                "params": [p for name, p in model.named_parameters() if not name.startswith("fc.")],
                "lr": LR_BACKBONE,
            },
        ],
        weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=2
    )

    best_auc = -np.inf
    best_state = None
    best_epoch = 0
    epochs_without_improvement = 0
    history = []

    print("\nDébut de l'entraînement ResNet18 2D...")
    for epoch in range(1, EPOCHS + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion)
        val_result = evaluate(model, val_loader, criterion=criterion)
        val_metrics = compute_metrics(val_result["y_true"], val_result["y_prob"])

        mlflow.log_metric("train_loss", float(train_loss), step=epoch)
        if val_result["loss"] is not None:
            mlflow.log_metric("val_loss", float(val_result["loss"]), step=epoch)
        log_metrics_to_mlflow(val_metrics, "val", step=epoch)

        val_auc = val_metrics["auroc"]

        # En cas d'échec du calcul AUROC, suivre AUPRC.
        score = val_auc if val_auc is not None else val_metrics["auprc"]
        if score is None:
            score = -val_result["loss"]

        scheduler.step(score)

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_result["loss"],
            **{f"val_{k}": v for k, v in val_metrics.items()},
        }
        history.append(row)

        print(
            f"Epoch {epoch:02d}/{EPOCHS} | "
            f"train_loss={train_loss:.4f} | "
            f"val_loss={val_result['loss']:.4f} | "
            f"val_AUROC={val_auc if val_auc is not None else float('nan'):.4f}"
        )

        if score > best_auc:
            best_auc = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            torch.save(best_state, OUT / "resnet18_best.pt")
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= PATIENCE:
            print("Early stopping.")
            break

    pd.DataFrame(history).to_csv(OUT / "training_history.csv", index=False)

    mlflow.log_metric("best_validation_score", float(best_auc))
    mlflow.log_param("best_epoch", best_epoch)

    if best_state is None:
        raise RuntimeError("Aucun meilleur modèle n'a été sauvegardé.")

    model.load_state_dict(best_state)

    # Le test n'est évalué qu'une fois, après sélection sur validation.
    test_result = evaluate(model, test_loader)
    metrics = compute_metrics(test_result["y_true"], test_result["y_prob"])
    log_metrics_to_mlflow(metrics, "test")

    predictions = pd.DataFrame({
        "PTID": test_result["ptids"],
        "target_true": test_result["y_true"],
        "probability_pMCI": test_result["y_prob"],
        "target_predicted": (test_result["y_prob"] >= 0.5).astype(int),
    })
    predictions.to_csv(OUT / "test_predictions_patient_level.csv", index=False)

    with open(OUT / "test_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)

    # Courbes ROC et Precision-Recall.
    if len(np.unique(test_result["y_true"])) == 2:
        fpr, tpr, _ = roc_curve(test_result["y_true"], test_result["y_prob"])
        plt.figure()
        plt.plot(fpr, tpr, label=f"AUROC = {metrics['auroc']:.3f}")
        plt.plot([0, 1], [0, 1], linestyle="--")
        plt.xlabel("False Positive Rate")
        plt.ylabel("True Positive Rate")
        plt.title("ResNet18 2D - ROC (test)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "test_roc.png", dpi=150)
        plt.close()

        precision, recall, _ = precision_recall_curve(
            test_result["y_true"], test_result["y_prob"]
        )
        plt.figure()
        plt.plot(recall, precision, label=f"AUPRC = {metrics['auprc']:.3f}")
        plt.xlabel("Recall")
        plt.ylabel("Precision")
        plt.title("ResNet18 2D - Precision-Recall (test)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(OUT / "test_pr.png", dpi=150)
        plt.close()

    print("\n========== RÉSULTATS TEST PATIENT-LEVEL ==========")
    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nFichiers enregistrés dans :", OUT)
    print("Entraînement terminé.")


def main():
    OUT.mkdir(parents=True, exist_ok=True)

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    with mlflow.start_run(run_name="ResNet18_ImageNet_Seed42"):
        mlflow.set_tag("model", "ResNet18")
        mlflow.set_tag("modality", "MRI_T1_2D")
        mlflow.set_tag("task", "pMCI_vs_sMCI")

        run_training()

        artifact_files = [
            "patient_splits.csv",
            "training_history.csv",
            "test_predictions_patient_level.csv",
            "test_metrics.json",
            "resnet18_best.pt",
            "test_roc.png",
            "test_pr.png",
        ]

        for filename in artifact_files:
            artifact_path = OUT / filename
            if artifact_path.exists():
                mlflow.log_artifact(
                    str(artifact_path),
                    artifact_path="resultats"
                )

        print("\\nRun MLflow :", mlflow.active_run().info.run_id)
        print("Expérience MLflow :", MLFLOW_EXPERIMENT_NAME)
        print("Base MLflow :", PROJECT_ROOT / "mlflow.db")


if __name__ == "__main__":
    warnings.filterwarnings("ignore", category=UserWarning)
    main()
