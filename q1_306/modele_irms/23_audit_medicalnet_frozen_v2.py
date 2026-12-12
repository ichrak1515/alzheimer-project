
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

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "medicalnet_3d_frozen_v2"
CSV_PATH = OUTPUT_DIR / "oof_predictions.csv"

print("Fichier analysé :", CSV_PATH)

# ============================================================
# 2. CHARGEMENT
# ============================================================

df = pd.read_csv(CSV_PATH)

required = [
    "PTID",
    "target",
    "probability_pMCI",
    "prediction",
]

missing_columns = [c for c in required if c not in df.columns]

if missing_columns:
    raise ValueError(f"Colonnes manquantes : {missing_columns}")

df["target"] = df["target"].astype(int)
df["prediction"] = df["prediction"].astype(int)
df["probability_pMCI"] = pd.to_numeric(
    df["probability_pMCI"], errors="raise"
)

if not df["target"].isin([0, 1]).all():
    raise ValueError("target doit contenir uniquement 0 et 1.")

if not df["prediction"].isin([0, 1]).all():
    raise ValueError("prediction doit contenir uniquement 0 et 1.")

if not df["probability_pMCI"].between(0, 1).all():
    raise ValueError("Les probabilités doivent être comprises entre 0 et 1.")

# ============================================================
# 3. QUALITE DES DONNEES
# ============================================================

print("\n========== AUDIT MEDICALNET FROZEN V2 ==========")

print("\nNombre de patients :", len(df))
print("PTID uniques :", df["PTID"].nunique())

print("\nValeurs manquantes :")
print(df[required].isna().sum())

print("\nDoublons PTID :", df["PTID"].duplicated().sum())

if df["PTID"].duplicated().any():
    raise ValueError("Des PTID sont dupliqués.")

print("\nDistribution réelle :")
print(df["target"].value_counts().sort_index())

print("\nDistribution prédictions :")
print(df["prediction"].value_counts().sort_index())

# ============================================================
# 4. METRIQUES GLOBALES
# ============================================================

y_true = df["target"]
y_pred = df["prediction"]
y_prob = df["probability_pMCI"]

auc = roc_auc_score(y_true, y_prob)
accuracy = accuracy_score(y_true, y_pred)
precision = precision_score(y_true, y_pred, zero_division=0)
recall = recall_score(y_true, y_pred, zero_division=0)
f1 = f1_score(y_true, y_pred, zero_division=0)

cm = confusion_matrix(y_true, y_pred, labels=[0, 1])

print("\n========== METRIQUES GLOBALES ==========")
print(f"OOF AUROC   : {auc:.4f}")
print(f"Accuracy    : {accuracy:.4f}")
print(f"Precision   : {precision:.4f}")
print(f"Recall      : {recall:.4f}")
print(f"F1-score    : {f1:.4f}")

print("\nMatrice de confusion :")
print(cm)

print("\nProbabilités selon la vraie classe :")
print(df.groupby("target")["probability_pMCI"].agg(
    ["count", "mean", "std", "median", "min", "max"]
))

# ============================================================
# 5. RESULTATS PAR FOLD
# ============================================================

if "fold" in df.columns:

    fold_results = []

    print("\n========== RESULTATS PAR FOLD ==========")

    for fold, part in df.groupby("fold"):

        yt = part["target"]
        yp = part["prediction"]
        ypr = part["probability_pMCI"]

        fold_auc = roc_auc_score(yt, ypr)

        metrics = {
            "fold": fold,
            "n_patients": len(part),
            "AUROC": fold_auc,
            "Accuracy": accuracy_score(yt, yp),
            "Precision": precision_score(
                yt, yp, zero_division=0
            ),
            "Recall": recall_score(
                yt, yp, zero_division=0
            ),
            "F1": f1_score(
                yt, yp, zero_division=0
            ),
        }

        fold_results.append(metrics)

        print(f"\n---------- FOLD {fold} ----------")
        for key, value in metrics.items():
            if key not in ["fold", "n_patients"]:
                print(f"{key:12s}: {value:.4f}")
            else:
                print(f"{key:12s}: {value}")

    fold_df = pd.DataFrame(fold_results)
    fold_df.to_csv(
        OUTPUT_DIR / "audit_metrics_by_fold.csv",
        index=False
    )

# ============================================================
# 6. ANALYSE DES ERREURS
# ============================================================

errors = df[df["target"] != df["prediction"]].copy()

errors["confidence_error"] = np.where(
    errors["target"] == 1,
    1 - errors["probability_pMCI"],
    errors["probability_pMCI"],
)

errors = errors.sort_values(
    "confidence_error",
    ascending=True
)

print("\n========== ANALYSE DES ERREURS ==========")

print("Nombre d'erreurs :", len(errors))
print(f"Taux d'erreur : {len(errors) / len(df):.2%}")

print("\nErreurs les plus confiantes :")

print(
    errors[
        [
            "PTID",
            "target",
            "probability_pMCI",
            "prediction",
            "confidence_error",
        ]
    ].head(20).to_string(index=False)
)

errors.to_csv(
    OUTPUT_DIR / "audit_errors.csv",
    index=False
)

print("\nFichiers sauvegardés :")
print(OUTPUT_DIR / "audit_metrics_by_fold.csv")
print(OUTPUT_DIR / "audit_errors.csv")

print("\n========== FIN AUDIT ==========")
