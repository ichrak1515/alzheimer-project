
from pathlib import Path
import json

import numpy as np
import pandas as pd
import mlflow

from sklearn.model_selection import RepeatedStratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
)

# ============================================================
# 1. CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "outputs" / "medicalnet_3d_frozen_v2"
OUT_DIR = DATA_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

MLFLOW_EXPERIMENT_NAME = "ADNI_MedicalNet3D_Repeated_CV"

# ============================================================
# 2. CHARGEMENT DES DONNÉES
# ============================================================

X = np.load(DATA_DIR / "features_medicalnet.npy")
y = np.load(DATA_DIR / "labels.npy")
metadata = pd.read_csv(DATA_DIR / "features_metadata.csv")

print("========== DONNÉES ==========")
print("X :", X.shape)
print("y :", y.shape)
print("Métadonnées :", metadata.shape)
print("sMCI :", int(np.sum(y == 0)))
print("pMCI :", int(np.sum(y == 1)))
print("Valeurs non finies :", int(np.sum(~np.isfinite(X))))

if X.ndim != 2:
    raise ValueError("X doit être une matrice 2D.")

if X.shape[0] != len(y) or len(y) != len(metadata):
    raise ValueError("Incohérence entre features, labels et métadonnées.")

if not np.isfinite(X).all():
    raise ValueError("Les features contiennent des valeurs non finies.")

if not np.isin(y, [0, 1]).all():
    raise ValueError("Les labels doivent être codés 0 et 1.")

if len(np.unique(y)) != 2:
    raise ValueError("La cible doit contenir deux classes.")

if np.min(np.bincount(y.astype(int))) < 5:
    raise ValueError("Chaque classe doit contenir au moins 5 patients.")

if "target" in metadata.columns:
    if not np.array_equal(metadata["target"].to_numpy(), y):
        raise ValueError("Les targets des métadonnées ne correspondent pas à y.")

if "PTID" in metadata.columns and metadata["PTID"].duplicated().any():
    raise ValueError("Des PTID sont dupliqués dans les métadonnées.")

# ============================================================
# 3. MODÈLE
# ============================================================

C_VALUE = 0.01
N_SPLITS = 5
N_REPEATS = 5
RANDOM_STATE = 42

model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=C_VALUE,
        class_weight="balanced",
        max_iter=5000,
        random_state=RANDOM_STATE
    ))
])

# ============================================================
# 4. VALIDATION CROISÉE RÉPÉTÉE
# ============================================================

cv = RepeatedStratifiedKFold(
    n_splits=N_SPLITS,
    n_repeats=N_REPEATS,
    random_state=RANDOM_STATE
)

results = []
all_predictions = []

print("\n========== VALIDATION CROISÉE RÉPÉTÉE ==========")

# Configuration MLflow
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

with mlflow.start_run(run_name="MedicalNet3D_Repeated_5x5"):

    mlflow.log_params({
        "model": "LogisticRegression",
        "features": "MedicalNet3D_Frozen",
        "n_patients": len(y),
        "n_features": X.shape[1],
        "n_splits": N_SPLITS,
        "n_repeats": N_REPEATS,
        "C": C_VALUE,
        "class_weight": "balanced",
        "max_iter": 5000,
        "random_state": RANDOM_STATE,
        "scaler": "StandardScaler",
    })

    for split_number, (train_idx, test_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_test)[:, 1]
        predictions = model.predict(X_test)

        auc = roc_auc_score(y_test, probabilities)
        accuracy = accuracy_score(y_test, predictions)
        precision = precision_score(
            y_test, predictions, zero_division=0
        )
        recall = recall_score(
            y_test, predictions, zero_division=0
        )
        f1 = f1_score(
            y_test, predictions, zero_division=0
        )

        repetition = (split_number - 1) // N_SPLITS + 1
        fold = (split_number - 1) % N_SPLITS + 1

        metrics = {
            "AUROC": auc,
            "Accuracy": accuracy,
            "Precision_pMCI": precision,
            "Recall_pMCI": recall,
            "F1_pMCI": f1,
        }

        results.append({
            "repetition": repetition,
            "fold": fold,
            **metrics,
        })

        mlflow.log_metrics(
            {f"fold_{key}": value for key, value in metrics.items()},
            step=split_number
        )

        for idx, prob, pred in zip(
            test_idx, probabilities, predictions
        ):
            row = {
                "repetition": repetition,
                "fold": fold,
                "patient_index": int(idx),
                "target_true": int(y[idx]),
                "probability_pMCI": float(prob),
                "target_predicted": int(pred),
            }

            if "PTID" in metadata.columns:
                row["PTID"] = metadata.iloc[idx]["PTID"]

            all_predictions.append(row)

        print(
            f"Répétition {repetition} | Fold {fold} : "
            f"AUROC={auc:.4f} | Accuracy={accuracy:.4f}"
        )

    # ========================================================
    # 5. RÉSUMÉ DES PERFORMANCES
    # ========================================================

    results_df = pd.DataFrame(results)

    metric_names = [
        "AUROC",
        "Accuracy",
        "Precision_pMCI",
        "Recall_pMCI",
        "F1_pMCI",
    ]

    summary_global = {}

    print("\n========== RÉSULTATS GLOBAUX ==========")

    for metric in metric_names:
        mean_value = results_df[metric].mean()
        std_value = results_df[metric].std()

        summary_global[f"{metric}_mean"] = float(mean_value)
        summary_global[f"{metric}_std"] = float(std_value)

        print(f"{metric} : {mean_value:.4f} ± {std_value:.4f}")

    # Résumé par répétition
    summary = results_df.groupby("repetition")[metric_names].mean()

    print("\n========== MOYENNE PAR RÉPÉTITION ==========")
    print(summary.round(4))

    # ========================================================
    # 6. SAUVEGARDE
    # ========================================================

    results_df.to_csv(
        OUT_DIR / "repeated_cv_fold_results.csv",
        index=False
    )

    summary.to_csv(
        OUT_DIR / "repeated_cv_summary.csv"
    )

    predictions_df = pd.DataFrame(all_predictions)

    predictions_df.to_csv(
        OUT_DIR / "repeated_cv_predictions.csv",
        index=False
    )

    with open(OUT_DIR / "repeated_cv_global_metrics.json", "w") as f:
        json.dump(summary_global, f, indent=4)

    # Métriques moyennes et écarts-types dans MLflow
    mlflow.log_metrics(summary_global)

    # Artefacts
    mlflow.log_artifact(
        str(OUT_DIR / "repeated_cv_fold_results.csv")
    )
    mlflow.log_artifact(
        str(OUT_DIR / "repeated_cv_summary.csv")
    )
    mlflow.log_artifact(
        str(OUT_DIR / "repeated_cv_predictions.csv")
    )
    mlflow.log_artifact(
        str(OUT_DIR / "repeated_cv_global_metrics.json")
    )

print("\nFichiers sauvegardés dans :", OUT_DIR)
print("Évaluation répétée terminée.")
