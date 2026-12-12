
"""
ADNI - Fine-tuning MedicalNet ResNet18 3D
Classification sMCI (0) vs pMCI (1).

- 305 patients, ordre identique aux features gelées v2.
- StratifiedKFold : 5 folds, shuffle=True, random_state=42.
- Validation interne : 15 % du train.
- Backbone gelé sauf layer4.
- BatchNorm toujours en mode eval.
- AMP + accumulation du gradient.
- Augmentations 3D légères.
"""

from pathlib import Path
import copy
import gc
import json
import random
import mlflow
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from monai.networks.nets import resnet18
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from tqdm import tqdm


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

CACHE_DIR = PROJECT_ROOT / "data" / "processed" / "mri_3d_cache"

FEATURE_DIR = PROJECT_ROOT / "outputs" / "medicalnet_3d_frozen_v2"

METADATA_CSV = FEATURE_DIR / "features_metadata.csv"

OUT_DIR = PROJECT_ROOT / "outputs" / "medicalnet_3d_finetune_cv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SEED = 42
N_SPLITS = 5


SHAPE = (96, 112, 96)

BATCH_SIZE = 1
ACCUM_STEPS = 8

MAX_EPOCHS = 25
PATIENCE = 6
MIN_DELTA = 0.005

INNER_VAL_FRACTION = 0.15

LR_BACKBONE = 1e-4
LR_HEAD = 1e-3
WEIGHT_DECAY = 1e-2

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

USE_AMP = DEVICE.type == "cuda"
MLFLOW_TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

MLFLOW_EXPERIMENT_NAME = "ADNI_MedicalNet3D_FineTuning_CV"

# ============================================================
# 2. REPRODUCTIBILITÉ
# ============================================================

def set_seed(seed):

    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. CHARGEMENT DE LA COHORTE
# ============================================================

def load_cohort():

    df = pd.read_csv(METADATA_CSV)

    df = df.drop_duplicates("PTID").reset_index(drop=True)

    required = {"PTID", "target"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"Colonnes manquantes : {required - set(df.columns)}"
        )

    keep = [
        (CACHE_DIR / f"{ptid}.npy").exists()
        for ptid in df["PTID"]
    ]

    df = df[keep].reset_index(drop=True)

    return df


# ============================================================
# 4. VÉRIFICATION DE LA COHORTE
# ============================================================

def verify_cohort(df):

    frozen_metadata = pd.read_csv(METADATA_CSV)

    if len(df) != 305:
        raise ValueError(
            f"Nombre de patients inattendu : {len(df)}"
        )

    if not df["PTID"].equals(
        frozen_metadata["PTID"].reset_index(drop=True)
    ):
        raise ValueError("Ordre des patients différent.")

    print("\n========== COHORTE ==========")

    print("Patients :", len(df))
    print("sMCI :", int((df["target"] == 0).sum()))
    print("pMCI :", int((df["target"] == 1).sum()))


# ============================================================
# 5. CHARGEMENT DES VOLUMES
# ============================================================

def load_volumes(df):

    volumes = np.zeros(
        (len(df), *SHAPE),
        dtype=np.float16
    )

    for i, ptid in enumerate(
        tqdm(df["PTID"], desc="Chargement IRM")
    ):

        path = CACHE_DIR / f"{ptid}.npy"

        v = np.load(path).astype(np.float32)

        if v.shape != SHAPE:
            raise ValueError(
                f"Dimensions incorrectes : {ptid} {v.shape}"
            )

        mask = v > 0

        if not mask.any():
            raise ValueError(f"Volume vide : {ptid}")

        mean = v[mask].mean()
        std = v[mask].std()

        v = np.where(
            mask,
            (v - mean) / (std + 1e-6),
            0
        )

        volumes[i] = v.astype(np.float16)

    return volumes


# ============================================================
# 6. AUGMENTATION 3D
# ============================================================

def augment_batch(x):

    b = x.shape[0]

    def random_angle(max_deg):

        return (
            torch.empty(b, device=x.device)
            .uniform_(-max_deg, max_deg)
            * np.pi / 180
        )

    ax = random_angle(5)
    ay = random_angle(5)
    az = random_angle(5)

    def rotation(a, i, j):

        r = torch.eye(
            3, device=x.device
        ).repeat(b, 1, 1)

        r[:, i, i] = torch.cos(a)
        r[:, i, j] = -torch.sin(a)

        r[:, j, i] = torch.sin(a)
        r[:, j, j] = torch.cos(a)

        return r

    R = (
        rotation(ax, 1, 2)
        @ rotation(ay, 0, 2)
        @ rotation(az, 0, 1)
    )

    scale = torch.empty(
        b, 1, 1, device=x.device
    ).uniform_(0.95, 1.05)

    shift = torch.empty(
        b, 3, 1, device=x.device
    ).uniform_(-0.04, 0.04)

    theta = torch.cat(
        [R * scale, shift],
        dim=2
    )

    grid = F.affine_grid(
        theta,
        x.shape,
        align_corners=False
    )

    mask = (x != 0).float()

    x = F.grid_sample(
        x,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False
    )

    mask = F.grid_sample(
        mask,
        grid,
        mode="nearest",
        padding_mode="zeros",
        align_corners=False
    )

    gain = torch.empty(
        b, 1, 1, 1, 1, device=x.device
    ).uniform_(0.9, 1.1)

    bias = torch.empty(
        b, 1, 1, 1, 1, device=x.device
    ).uniform_(-0.1, 0.1)

    x = (x * gain + bias) * mask

    noise = torch.randn_like(x) * 0.03

    return (x + noise) * mask


# ============================================================
# 7. MODÈLE
# ============================================================

class Net(nn.Module):

    def __init__(self):

        super().__init__()

        self.backbone = resnet18(
            pretrained=True,
            spatial_dims=3,
            n_input_channels=1,
            feed_forward=False,
            shortcut_type="A",
            bias_downsample=True
        )

        self.head = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(512, 1)
        )

        for name, param in self.backbone.named_parameters():

            param.requires_grad = name.startswith("layer4")

    def forward(self, x):

        features = self.backbone(x)

        return self.head(features).squeeze(1)


def set_train_mode(model):

    model.train()

    for module in model.modules():

        if isinstance(module, nn.BatchNorm3d):
            module.eval()


# ============================================================
# 8. PRÉDICTION
# ============================================================

def predict(model, volumes, indices):

    model.eval()

    probabilities = []

    with torch.inference_mode():

        for i in range(len(indices)):

            idx = indices[i:i + 1]

            x = torch.from_numpy(
                volumes[idx].astype(np.float32)
            )

            x = x.unsqueeze(1).to(DEVICE)

            with torch.autocast(
                device_type=DEVICE.type,
                dtype=torch.float16,
                enabled=USE_AMP
            ):

                logits = model(x)

            prob = torch.sigmoid(logits.float())

            probabilities.append(
                prob.cpu().numpy()
            )

    return np.concatenate(probabilities)


# ============================================================
# 9. ENTRAÎNEMENT D'UNE EPOCH
# ============================================================

def train_one_epoch(
    model,
    volumes,
    y,
    indices,
    optimizer,
    scaler,
    criterion
):

    set_train_mode(model)

    order = np.random.permutation(indices)

    losses = []

    optimizer.zero_grad(set_to_none=True)

    n_batches = int(
        np.ceil(len(order) / BATCH_SIZE)
    )

    for i in range(n_batches):

        batch_idx = order[
            i * BATCH_SIZE:(i + 1) * BATCH_SIZE
        ]

        x = torch.from_numpy(
            volumes[batch_idx].astype(np.float32)
        )

        x = x.unsqueeze(1).to(DEVICE)

        target = torch.from_numpy(
            y[batch_idx].astype(np.float32)
        ).to(DEVICE)

        x = augment_batch(x)

        with torch.autocast(
            device_type=DEVICE.type,
            dtype=torch.float16,
            enabled=USE_AMP
        ):

            logits = model(x)

        loss = criterion(logits.float(), target)

        scaler.scale(
            loss / ACCUM_STEPS
        ).backward()

        losses.append(loss.item())

        if (
            (i + 1) % ACCUM_STEPS == 0
            or i + 1 == n_batches
        ):

            scaler.step(optimizer)
            scaler.update()

            optimizer.zero_grad(set_to_none=True)

    return float(np.mean(losses))


# ============================================================
# 10. ENTRAÎNEMENT D'UN FOLD
# ============================================================

def run_fold(
    fold,
    train_idx,
    test_idx,
    volumes,
    y
):

    set_seed(SEED + fold)

    tr_idx, val_idx = train_test_split(
        train_idx,
        test_size=INNER_VAL_FRACTION,
        stratify=y[train_idx],
        random_state=SEED + fold
    )

    model = Net().to(DEVICE)

    n_pos = int((y[tr_idx] == 1).sum())
    n_neg = int((y[tr_idx] == 0).sum())

    criterion = nn.BCEWithLogitsLoss(
        pos_weight=torch.tensor(
            [n_neg / max(n_pos, 1)],
            device=DEVICE
        )
    )

    optimizer = torch.optim.AdamW(
        [
            {
                "params": [
                    p for p in model.backbone.parameters()
                    if p.requires_grad
                ],
                "lr": LR_BACKBONE
            },
            {
                "params": model.head.parameters(),
                "lr": LR_HEAD
            }
        ],
        weight_decay=WEIGHT_DECAY
    )

    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=USE_AMP
    )

    best_auc = -np.inf
    best_state = None
    best_epoch = 0
    wait = 0

    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        train_loss = train_one_epoch(
            model,
            volumes,
            y,
            tr_idx,
            optimizer,
            scaler,
            criterion
        )

        val_prob = predict(
            model,
            volumes,
            val_idx
        )

        val_auc = roc_auc_score(
            y[val_idx],
            val_prob
        )

        history.append({
            "fold": fold,
            "epoch": epoch,
            "train_loss": train_loss,
            "val_auroc": val_auc
        })

        print(
            f"  Epoch {epoch:02d}/{MAX_EPOCHS} "
            f"| loss={train_loss:.4f} "
            f"| val_AUROC={val_auc:.4f}"
        )

        if val_auc > best_auc + MIN_DELTA:

            best_auc = val_auc
            best_epoch = epoch
            wait = 0

            best_state = copy.deepcopy(
                model.state_dict()
            )

        else:

            wait += 1

            if wait >= PATIENCE:

                print("  Early stopping.")
                break

    if best_state is None:
        raise RuntimeError("Aucun meilleur modèle sauvegardé.")

    model.load_state_dict(best_state)

    test_prob = predict(
        model,
        volumes,
        test_idx
    )

    test_auc = roc_auc_score(
        y[test_idx],
        test_prob
    )

    test_acc = accuracy_score(
        y[test_idx],
        (test_prob >= 0.5).astype(int)
    )

    print(
        f"\n>> Fold {fold} "
        f"| best_epoch={best_epoch} "
        f"| val_AUROC={best_auc:.4f} "
        f"| TEST_AUROC={test_auc:.4f} "
        f"| TEST_Accuracy={test_acc:.4f}"
    )

    del model, optimizer, scaler, best_state

    gc.collect()

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return (
        test_prob,
        test_auc,
        test_acc,
        best_epoch,
        history
    )


# ============================================================
# 11. PROGRAMME PRINCIPAL
# ============================================================


def main():

    set_seed(SEED)

    # ========================================================
    # CONFIGURATION MLFLOW
    # ========================================================

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    print("Device :", DEVICE)

    if torch.cuda.is_available():
        print("GPU :", torch.cuda.get_device_name(0))

    # Un seul run pour toute la validation croisée
    with mlflow.start_run(run_name="MedicalNet3D_FineTuning_5Fold"):

        mlflow.set_tag("model", "MedicalNet ResNet18 3D")
        mlflow.set_tag("strategy", "Partial Fine-Tuning")
        mlflow.set_tag("backbone_trainable", "layer4")
        mlflow.set_tag("evaluation", "StratifiedKFold 5")
        mlflow.set_tag("cohort", "ADNI_305")

        # ====================================================
        # PARAMÈTRES
        # ====================================================

        mlflow.log_params({
            "seed": SEED,
            "n_splits": N_SPLITS,
            "shape": str(SHAPE),
            "batch_size": BATCH_SIZE,
            "accum_steps": ACCUM_STEPS,
            "max_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "min_delta": MIN_DELTA,
            "inner_val_fraction": INNER_VAL_FRACTION,
            "lr_backbone": LR_BACKBONE,
            "lr_head": LR_HEAD,
            "weight_decay": WEIGHT_DECAY,
            "backbone": "MedicalNet_ResNet18_3D",
            "trainable_layer": "layer4",
            "optimizer": "AdamW",
            "loss": "BCEWithLogitsLoss",
            "augmentation": True,
            "amp": USE_AMP,
            "device": str(DEVICE)
        })

        # ====================================================
        # CHARGEMENT DES DONNÉES
        # ====================================================

        df = load_cohort()
        verify_cohort(df)

        y = df["target"].to_numpy(dtype=int)

        mlflow.log_param("n_patients", len(df))
        mlflow.log_param("n_sMCI", int((y == 0).sum()))
        mlflow.log_param("n_pMCI", int((y == 1).sum()))

        volumes = load_volumes(df)

        print("\nVolumes :", volumes.shape)

        # ====================================================
        # VALIDATION CROISÉE
        # ====================================================

        cv = StratifiedKFold(
            n_splits=N_SPLITS,
            shuffle=True,
            random_state=SEED
        )

        oof = np.zeros(len(df), dtype=float)
        fold_ids = np.zeros(len(df), dtype=int)

        aucs = []
        accuracies = []
        best_epochs = []
        all_history = []

        for fold, (train_idx, test_idx) in enumerate(
            cv.split(np.zeros(len(y)), y),
            start=1
        ):

            print(
                f"\n========== FOLD {fold}/{N_SPLITS} "
                f"| train={len(train_idx)} "
                f"| test={len(test_idx)} =========="
            )

            (
                probabilities,
                auc,
                accuracy,
                best_epoch,
                history
            ) = run_fold(
                fold,
                train_idx,
                test_idx,
                volumes,
                y
            )

            oof[test_idx] = probabilities
            fold_ids[test_idx] = fold

            aucs.append(auc)
            accuracies.append(accuracy)
            best_epochs.append(best_epoch)

            all_history.extend(history)

            # ----------------------------------------------
            # MÉTRIQUES DU FOLD DANS MLFLOW
            # ----------------------------------------------

            mlflow.log_metrics({
                f"fold_{fold}_auroc": float(auc),
                f"fold_{fold}_accuracy": float(accuracy),
                f"fold_{fold}_best_epoch": float(best_epoch)
            })

        aucs = np.array(aucs)
        accuracies = np.array(accuracies)

        oof_auc = roc_auc_score(y, oof)

        mean_auc = float(aucs.mean())
        std_auc = float(aucs.std())

        mean_accuracy = float(accuracies.mean())
        std_accuracy = float(accuracies.std())

        # ====================================================
        # RÉSULTATS GLOBAUX
        # ====================================================

        print("\n========== RÉSULTATS FINAUX ==========")

        for i in range(N_SPLITS):
            print(
                f"Fold {i + 1}: "
                f"AUROC={aucs[i]:.4f} "
                f"| Accuracy={accuracies[i]:.4f} "
                f"| best_epoch={best_epochs[i]}"
            )

        print(
            f"\nAUROC CV : {mean_auc:.4f} ± {std_auc:.4f}"
        )

        print(
            f"Accuracy CV : "
            f"{mean_accuracy:.4f} ± {std_accuracy:.4f}"
        )

        print(f"AUROC OOF : {oof_auc:.4f}")

        print(
            "Référence gelée : "
            "0.6372 ± 0.0142"
        )

        # ====================================================
        # SAUVEGARDE LOCALE
        # ====================================================

        pd.DataFrame({
            "PTID": df["PTID"],
            "target": y,
            "fold": fold_ids,
            "probability_pMCI": oof
        }).to_csv(
            OUT_DIR / "oof_predictions.csv",
            index=False
        )

        pd.DataFrame(
            all_history
        ).to_csv(
            OUT_DIR / "training_history.csv",
            index=False
        )

        results = {
            "fold_auroc": aucs.tolist(),
            "mean_auroc": mean_auc,
            "std_auroc": std_auc,
            "oof_auroc": float(oof_auc),
            "fold_accuracy": accuracies.tolist(),
            "mean_accuracy": mean_accuracy,
            "std_accuracy": std_accuracy,
            "best_epochs": best_epochs,
            "config": {
                "seed": SEED,
                "batch_size": BATCH_SIZE,
                "accum_steps": ACCUM_STEPS,
                "max_epochs": MAX_EPOCHS,
                "patience": PATIENCE,
                "lr_backbone": LR_BACKBONE,
                "lr_head": LR_HEAD
            }
        }

        with open(
            OUT_DIR / "cv_results.json",
            "w",
            encoding="utf-8"
        ) as f:
            json.dump(results, f, indent=4)

        # ====================================================
        # MÉTRIQUES GLOBALES MLFLOW
        # ====================================================

        mlflow.log_metrics({
            "mean_auroc": mean_auc,
            "std_auroc": std_auc,
            "oof_auroc": float(oof_auc),
            "mean_accuracy": mean_accuracy,
            "std_accuracy": std_accuracy,
            "mean_best_epoch": float(np.mean(best_epochs))
        })

        # ====================================================
        # ARTEFACTS MLFLOW
        # ====================================================

        mlflow.log_artifacts(str(OUT_DIR))

        print("\nRésultats sauvegardés dans :", OUT_DIR)
        print("Run MLflow :", mlflow.active_run().info.run_id)

    print("\n========== FIN ==========")


if __name__ == "__main__":
    main()


if __name__ == "__main__":
    main()
