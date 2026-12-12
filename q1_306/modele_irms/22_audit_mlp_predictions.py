
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
)

# ============================================================
# 1. CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PATH = (
    PROJECT_ROOT
    / "outputs"
    / "medicalnet_3d_mlp_best_val_loss_cv"
    / "oof_predictions.csv"
)

# ============================================================
# 2. CHARGEMENT
# ============================================================

df = pd.read_csv(PATH)

required_columns = [
    "PTID",
    "target",
    "fold",
    "probability_pMCI",
    "predicted",
]

missing = set(required_columns) - set(df.columns)

if missing:
    raise ValueError(f"Colonnes manquantes : {missing}")

y_true = df["target"].astype(int)
y_pred = df["predicted"].astype(int)
y_prob = df["probability_pMCI"].astype(float)

print("========== AUDIT MLP BEST VAL LOSS ==========")

print("\nNombre de patients :", len(df))
print("Nombre de PTID uniques :", df["PTID"].nunique())

print("\nValeurs manquantes :")
print(df[required_columns].isna().sum())

print("\nDoublons PTID :", df["PTID"].duplicated().sum())

# ============================================================
# 3. DISTRIBUTION DES CLASSES
# ============================================================

print("\n========== DISTRIBUTION ==========")

print("\nClasses réelles :")
print(y_true.value_counts().sort_index())

print("\nPrédictions :")
print(y_pred.value_counts().sort_index())

print("\nStatistiques des probabilités :")
print(y_prob.describe())

print("\nProbabilités selon la vraie classe :")
print(
    df.groupby("target")["probability_pMCI"]
    .agg(["count", "mean", "std", "median", "min", "max"])
)

# ============================================================
# 4. METRIQUES GLOBALES
# ============================================================

print("\n========== METRIQUES GLOBALES ==========")

auc = roc_auc_score(y_true, y_prob)
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

print(f"OOF AUROC   : {auc:.4f}")
print(f"Accuracy    : {accuracy:.4f}")
print(f"Precision   : {precision:.4f}")
print(f"Recall      : {recall:.4f}")
print(f"F1-score    : {f1:.4f}")

print("\nMatrice de confusion :")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

# ============================================================
# 5. RESULTATS PAR FOLD
# ============================================================

print("\n========== RESULTATS PAR FOLD ==========")

fold_results = []

for fold, group in df.groupby("fold"):

    yt = group["target"].astype(int)
    yp = group["predicted"].astype(int)
    yprob = group["probability_pMCI"].astype(float)

    fold_auc = roc_auc_score(yt, yprob)

    fold_acc = accuracy_score(yt, yp)
    fold_precision = precision_score(yt, yp, zero_division=0)
    fold_recall = recall_score(yt, yp, zero_division=0)
    fold_f1 = f1_score(yt, yp, zero_division=0)

    print(f"\n---------- FOLD {fold} ----------")
    print("Patients :", len(group))
    print(f"AUROC     : {fold_auc:.4f}")
    print(f"Accuracy  : {fold_acc:.4f}")
    print(f"Precision : {fold_precision:.4f}")
    print(f"Recall    : {fold_recall:.4f}")
    print(f"F1-score  : {fold_f1:.4f}")

    print("Matrice de confusion :")
    print(confusion_matrix(yt, yp, labels=[0, 1]))

    fold_results.append({
        "fold": fold,
        "n_patients": len(group),
        "AUROC": fold_auc,
        "Accuracy": fold_acc,
        "Precision": fold_precision,
        "Recall": fold_recall,
        "F1": fold_f1,
    })

# ============================================================
# 6. ANALYSE DES ERREURS
# ============================================================

print("\n========== ANALYSE DES ERREURS ==========")

errors = df[df["target"] != df["predicted"]].copy()

print("Nombre d'erreurs :", len(errors))
print(f"Taux d'erreur : {len(errors) / len(df):.2%}")

print("\nErreurs les plus confiantes :")

errors["confidence_error"] = np.where(
    errors["target"] == 1,
    1 - errors["probability_pMCI"],
    errors["probability_pMCI"],
)

print(
    errors.sort_values("confidence_error", ascending=False)[
        ["PTID", "target", "fold", "probability_pMCI", "predicted"]
    ].head(20).to_string(index=False)
)

# ============================================================
# 7. EXPORT
# ============================================================

out_dir = PATH.parent

pd.DataFrame(fold_results).to_csv(
    out_dir / "audit_metrics_by_fold.csv",
    index=False
)

errors.to_csv(
    out_dir / "audit_errors.csv",
    index=False
)

print("\nFichiers sauvegardés :")
print(out_dir / "audit_metrics_by_fold.csv")
print(out_dir / "audit_errors.csv")

print("\n========== FIN AUDIT ==========")
