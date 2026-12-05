
from pathlib import Path
import json
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import mlflow

from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 1. CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "outputs" / "medicalnet_3d_frozen_v2"

OUT_DIR = PROJECT_ROOT / "outputs" / "medicalnet_3d_mlp_best_val_loss_cv"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES_FILE = DATA_DIR / "features_medicalnet.npy"
METADATA_FILE = DATA_DIR / "features_metadata.csv"
LABELS_FILE = DATA_DIR / "labels.npy"

MLFLOW_TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

MLFLOW_EXPERIMENT_NAME = "ADNI_MedicalNet3D_MLP_BestValLoss_CV"

SEED = 42
N_SPLITS = 5
MAX_EPOCHS = 150
PATIENCE = 20
BATCH_SIZE = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-2

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 2. ARCHITECTURE MLP
# ============================================================

class MedicalNetMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.4),

            nn.Linear(128, 32),
            nn.ReLU(),
            nn.Dropout(0.3),

            nn.Linear(32, 1)
        )

    def forward(self, x):
        return self.network(x).squeeze(1)


# ============================================================
# 3. ENTRAINEMENT
# ============================================================

def train_model(X_train, y_train, X_val, y_val, fold):

    model = MedicalNetMLP(X_train.shape[1]).to(DEVICE)

    # pos_weight est calcule uniquement sur les donnees train du fold.
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())

    pos_weight = torch.tensor(
        [n_neg / max(n_pos, 1)],
        dtype=torch.float32,
        device=DEVICE
    )

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    criterion_val = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY
    )

    train_dataset = TensorDataset(
        torch.tensor(X_train, dtype=torch.float32),
        torch.tensor(y_train, dtype=torch.float32)
    )

    generator = torch.Generator()
    generator.manual_seed(SEED + fold)

    loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    val_x = torch.tensor(
        X_val,
        dtype=torch.float32,
        device=DEVICE
    )
    val_y = torch.tensor(
        y_val,
        dtype=torch.float32,
        device=DEVICE
    )

    # Selection du meilleur modele selon la validation loss.
    best_loss = float("inf")
    best_auc = float("nan")
    best_state = None
    best_epoch = 0
    patience_counter = 0
    history = []

    for epoch in range(1, MAX_EPOCHS + 1):

        model.train()
        train_losses = []

        for xb, yb in loader:
            xb = xb.to(DEVICE)
            yb = yb.to(DEVICE)

            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            train_losses.append(loss.item())

        model.eval()

        with torch.no_grad():
            val_logits = model(val_x)
            val_loss = criterion_val(val_logits, val_y).item()
            val_prob = torch.sigmoid(val_logits).cpu().numpy()

        # L'AUROC est conservee pour le suivi, pas pour la selection.
        val_auc = roc_auc_score(y_val, val_prob)

        history.append({
            "fold": fold,
            "epoch": epoch,
            "train_loss": float(np.mean(train_losses)),
            "val_loss": float(val_loss),
            "val_auc": float(val_auc),
            "best_val_loss_so_far": float(min(best_loss, val_loss))
        })

        if val_loss < best_loss:
            best_loss = float(val_loss)
            best_auc = float(val_auc)
            best_state = {
                k: v.detach().cpu().clone()
                for k, v in model.state_dict().items()
            }
            best_epoch = epoch
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= PATIENCE:
            break

    if best_state is None:
        raise RuntimeError(f"Aucun modele valide pour le fold {fold}")

    model.load_state_dict(best_state)
    model.eval()

    return model, best_epoch, best_loss, best_auc, history


# ============================================================
# 4. CHARGEMENT ET VERIFICATIONS
# ============================================================

set_seed(SEED)

print("Device :", DEVICE)

for file in [FEATURES_FILE, METADATA_FILE, LABELS_FILE]:
    if not file.exists():
        raise FileNotFoundError(file)

X = np.load(FEATURES_FILE).astype(np.float32)
labels = np.load(LABELS_FILE).astype(np.int64)

df = pd.read_csv(METADATA_FILE)

print("\n========== DONNEES ==========")
print("Features :", X.shape)
print("Labels :", labels.shape)
print("Metadata :", df.shape)

if "PTID" not in df.columns:
    raise ValueError("Colonne PTID absente du metadata.")

if "target" not in df.columns:
    raise ValueError("Colonne target absente du metadata.")

if X.ndim != 2:
    raise ValueError("Les features doivent être une matrice 2D.")

if len(X) != len(df) or len(labels) != len(df):
    raise ValueError("Nombre de lignes incohérent entre les fichiers.")

y = df["target"].to_numpy(dtype=np.int64)

if not np.array_equal(y, labels):
    raise ValueError(
        "Les labels metadata.csv et labels.npy ne correspondent pas."
    )

if not np.isfinite(X).all():
    raise ValueError("Les features contiennent des valeurs non finies.")

if set(np.unique(y)) != {0, 1}:
    raise ValueError("Les labels doivent être codés 0 et 1.")

print("sMCI :", int((y == 0).sum()))
print("pMCI :", int((y == 1).sum()))
print("Dimensions des features :", X.shape[1])


# ============================================================
# 5. CONFIGURATION MLFLOW
# ============================================================

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

print("\nMLflow URI :", MLFLOW_TRACKING_URI)
print("MLflow experiment :", MLFLOW_EXPERIMENT_NAME)


# ============================================================
# 6. VALIDATION CROISEE ET SUIVI MLFLOW
# ============================================================

with mlflow.start_run(run_name="MedicalNet3D_MLP_5Fold_BestValLoss"):

    mlflow.set_tags({
        "model": "MedicalNet3D_MLP",
        "backbone": "MedicalNet3D_Frozen",
        "evaluation": "StratifiedKFold_5",
        "cohort": "ADNI_305",
        "validation": "Internal_15_percent",
        "model_selection": "Minimum_Weighted_BCE_Validation_Loss"
    })

    mlflow.log_params({
        "seed": SEED,
        "n_splits": N_SPLITS,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "optimizer": "AdamW",
        "loss": "BCEWithLogitsLoss",
        "model_selection_criterion": "weighted_validation_loss",
        "scaler": "StandardScaler",
        "architecture": "512-128-32-1",
        "dropout_1": 0.4,
        "dropout_2": 0.3,
        "validation_fraction": 0.15,
        "n_patients": len(y),
        "n_features": X.shape[1],
        "n_sMCI": int((y == 0).sum()),
        "n_pMCI": int((y == 1).sum()),
        "device": str(DEVICE)
    })

    skf = StratifiedKFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=SEED
    )

    oof_prob = np.zeros(len(y), dtype=np.float32)
    oof_fold = np.zeros(len(y), dtype=np.int64)

    fold_results = []
    all_history = []

    print("\n========== VALIDATION CROISEE ==========")

    for fold, (train_idx, test_idx) in enumerate(
        skf.split(X, y), start=1
    ):

        print(f"\n---------- FOLD {fold} ----------")

        set_seed(SEED + fold)

        fit_idx, val_idx = train_test_split(
            train_idx,
            test_size=0.15,
            stratify=y[train_idx],
            random_state=SEED + fold
        )

        scaler = StandardScaler()

        X_fit = scaler.fit_transform(
            X[fit_idx]
        ).astype(np.float32)

        X_val = scaler.transform(
            X[val_idx]
        ).astype(np.float32)

        X_test = scaler.transform(
            X[test_idx]
        ).astype(np.float32)

        model, best_epoch, best_val_loss, best_val_auc, history = train_model(
            X_fit,
            y[fit_idx],
            X_val,
            y[val_idx],
            fold
        )

        all_history.extend(history)

        model.eval()

        with torch.no_grad():

            test_x = torch.tensor(
                X_test,
                dtype=torch.float32,
                device=DEVICE
            )

            test_logits = model(test_x)
            test_prob = torch.sigmoid(test_logits).cpu().numpy()

        test_pred = (test_prob >= 0.5).astype(int)

        auc = roc_auc_score(y[test_idx], test_prob)
        acc = accuracy_score(y[test_idx], test_pred)

        precision = precision_score(
            y[test_idx], test_pred, zero_division=0
        )

        recall = recall_score(
            y[test_idx], test_pred, zero_division=0
        )

        f1 = f1_score(
            y[test_idx], test_pred, zero_division=0
        )

        oof_prob[test_idx] = test_prob
        oof_fold[test_idx] = fold

        result = {
            "fold": fold,
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "best_val_auc_at_best_loss_epoch": best_val_auc,
            "test_auc": auc,
            "accuracy": acc,
            "precision_pMCI": precision,
            "recall_pMCI": recall,
            "f1_pMCI": f1
        }

        fold_results.append(result)

        mlflow.log_metrics({
            f"fold_{fold}_test_auc": float(auc),
            f"fold_{fold}_accuracy": float(acc),
            f"fold_{fold}_precision_pMCI": float(precision),
            f"fold_{fold}_recall_pMCI": float(recall),
            f"fold_{fold}_f1_pMCI": float(f1),
            f"fold_{fold}_best_val_loss": float(best_val_loss),
            f"fold_{fold}_val_auc_at_best_loss_epoch": float(best_val_auc),
            f"fold_{fold}_best_epoch": float(best_epoch)
        })

        print(
            f"Best epoch: {best_epoch} | "
            f"Best Val Loss: {best_val_loss:.6f} | "
            f"Val AUROC at selected epoch: {best_val_auc:.4f}"
        )

        print(
            f"Test AUROC: {auc:.4f} | "
            f"Accuracy: {acc:.4f} | "
            f"Precision: {precision:.4f} | "
            f"Recall: {recall:.4f} | "
            f"F1: {f1:.4f}"
        )

    # ========================================================
    # 7. RESULTATS GLOBAUX
    # ========================================================

    oof_pred = (oof_prob >= 0.5).astype(int)
    oof_auc = roc_auc_score(y, oof_prob)

    results_df = pd.DataFrame(fold_results)

    print("\n========== RESULTATS GLOBAUX ==========")

    metrics = [
        "test_auc",
        "accuracy",
        "precision_pMCI",
        "recall_pMCI",
        "f1_pMCI"
    ]

    for metric in metrics:

        print(
            f"{metric}: "
            f"{results_df[metric].mean():.4f} "
            f"+/- {results_df[metric].std(ddof=1):.4f}"
        )

    print("\nOOF AUROC :", round(oof_auc, 4))

    cm = confusion_matrix(y, oof_pred)

    print("\nMatrice de confusion OOF :")
    print(cm)

    # ========================================================
    # 8. SAUVEGARDE DES RESULTATS
    # ========================================================

    predictions = df[["PTID", "target"]].copy()
    predictions["fold"] = oof_fold
    predictions["probability_pMCI"] = oof_prob
    predictions["predicted"] = oof_pred

    predictions.to_csv(
        OUT_DIR / "oof_predictions.csv",
        index=False
    )

    results_df.to_csv(
        OUT_DIR / "fold_results.csv",
        index=False
    )

    pd.DataFrame(all_history).to_csv(
        OUT_DIR / "training_history.csv",
        index=False
    )

    pd.DataFrame(
        cm,
        index=["true_sMCI", "true_pMCI"],
        columns=["pred_sMCI", "pred_pMCI"]
    ).to_csv(
        OUT_DIR / "oof_confusion_matrix.csv"
    )

    summary = {
        "model_selection_criterion": "minimum_weighted_validation_BCE_loss",
        "n_patients": int(len(y)),
        "n_features": int(X.shape[1]),
        "mean_auc": float(results_df["test_auc"].mean()),
        "std_auc": float(results_df["test_auc"].std(ddof=1)),
        "oof_auc": float(oof_auc),
        "mean_accuracy": float(results_df["accuracy"].mean()),
        "std_accuracy": float(results_df["accuracy"].std(ddof=1)),
        "mean_precision_pMCI": float(results_df["precision_pMCI"].mean()),
        "mean_recall_pMCI": float(results_df["recall_pMCI"].mean()),
        "mean_f1_pMCI": float(results_df["f1_pMCI"].mean())
    }

    with open(
        OUT_DIR / "summary.json",
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(summary, f, indent=4)

    # ========================================================
    # 9. ENREGISTREMENT MLFLOW
    # ========================================================

    mlflow.log_metrics({
        "mean_auc": float(results_df["test_auc"].mean()),
        "std_auc": float(results_df["test_auc"].std(ddof=1)),
        "oof_auc": float(oof_auc),
        "mean_accuracy": float(results_df["accuracy"].mean()),
        "std_accuracy": float(results_df["accuracy"].std(ddof=1)),
        "mean_precision_pMCI": float(results_df["precision_pMCI"].mean()),
        "mean_recall_pMCI": float(results_df["recall_pMCI"].mean()),
        "mean_f1_pMCI": float(results_df["f1_pMCI"].mean())
    })

    mlflow.log_artifacts(str(OUT_DIR))

    print("\nRésultats sauvegardés dans :", OUT_DIR)
    print("Run MLflow :", mlflow.active_run().info.run_id)

print("\n========== FIN ==========")
