
from pathlib import Path
import json
import numpy as np
import pandas as pd
import mlflow

from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    cross_val_predict
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

# =====================================================
# CONFIGURATION DES PATHS
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = (
    PROJECT_ROOT / "outputs" / "medicalnet_3d_frozen_v2"
)

OUT_DIR = DATA_DIR
OUT_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_TRACKING_URI = (
    f"sqlite:///{(PROJECT_ROOT / 'mlflow.db').as_posix()}"
)

MLFLOW_EXPERIMENT_NAME = "ADNI_MedicalNet3D_Frozen_CV"

# =====================================================
# CONFIGURATION EXPERIMENTALE
# =====================================================

SEED = 42
N_SPLITS = 5
C_VALUE = 0.01
MAX_ITER = 2000

# =====================================================
# CHARGEMENT DES DONNÉES
# =====================================================

X = np.load(DATA_DIR / "features_medicalnet.npy")
y = np.load(DATA_DIR / "labels.npy")

metadata = pd.read_csv(
    DATA_DIR / "features_metadata.csv"
)

print("========== DONNÉES ==========")
print("X :", X.shape)
print("y :", y.shape)
print("sMCI :", int((y == 0).sum()))
print("pMCI :", int((y == 1).sum()))

assert X.shape[0] == len(y) == len(metadata)
assert X.shape[1] == 512
assert np.isfinite(X).all()
assert set(np.unique(y)) == {0, 1}

if metadata["PTID"].duplicated().any():
    raise ValueError("PTID dupliqués dans les métadonnées.")

if not np.array_equal(
    metadata["target"].to_numpy(),
    y
):
    raise ValueError("Incohérence entre metadata.target et labels.npy.")

if np.min(np.bincount(y)) < N_SPLITS:
    raise ValueError("Pas assez de patients dans une classe pour 5 folds.")

# =====================================================
# PIPELINE ET VALIDATION CROISÉE
# =====================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=SEED
)

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        C=C_VALUE,
        class_weight="balanced",
        max_iter=MAX_ITER,
        random_state=SEED
    ))
])

# =====================================================
# INITIALISATION MLFLOW
# =====================================================

mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

with mlflow.start_run(run_name="MedicalNet3D_Frozen_LogReg_CV"):

    mlflow.set_tags({
        "model": "MedicalNet_ResNet18_3D",
        "feature_extractor": "Frozen",
        "classifier": "LogisticRegression",
        "modality": "MRI_T1_3D",
        "task": "pMCI_vs_sMCI",
        "validation": "StratifiedKFold_5"
    })

    mlflow.log_params({
        "seed": SEED,
        "n_splits": N_SPLITS,
        "features": X.shape[1],
        "patients": len(y),
        "classifier": "LogisticRegression",
        "C": C_VALUE,
        "class_weight": "balanced",
        "max_iter": MAX_ITER,
        "scaler": "StandardScaler",
        "cv_strategy": "StratifiedKFold"
    })

    # =================================================
    # VALIDATION CROISÉE
    # =================================================

    print("\n========== VALIDATION CROISÉE ==========")

    results = cross_validate(
        pipeline,
        X,
        y,
        cv=cv,
        scoring={
            "auroc": "roc_auc",
            "accuracy": "accuracy"
        },
        return_train_score=False,
        n_jobs=1
    )

    auroc_scores = results["test_auroc"]
    accuracy_scores = results["test_accuracy"]

    for i, (auc, acc) in enumerate(
        zip(auroc_scores, accuracy_scores), start=1
    ):
        print(
            f"Fold {i}: "
            f"AUROC={auc:.4f} | Accuracy={acc:.4f}"
        )

        mlflow.log_metrics({
            "fold_auroc": float(auc),
            "fold_accuracy": float(acc)
        }, step=i)

    mean_auc = float(auroc_scores.mean())
    std_auc = float(auroc_scores.std())

    mean_acc = float(accuracy_scores.mean())
    std_acc = float(accuracy_scores.std())

    print(f"\nAUROC CV : {mean_auc:.4f} ± {std_auc:.4f}")
    print(f"Accuracy CV : {mean_acc:.4f} ± {std_acc:.4f}")

    mlflow.log_metrics({
        "mean_auroc": mean_auc,
        "std_auroc": std_auc,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc
    })

    # =================================================
    # PRÉDICTIONS OUT-OF-FOLD
    # =================================================

    probabilities = cross_val_predict(
        pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    oof_auc = float(roc_auc_score(y, probabilities))
    oof_accuracy = float(accuracy_score(y, predictions))

    print("\n========== PRÉDICTIONS OOF ==========")
    print("AUROC global :", round(oof_auc, 4))
    print("Accuracy :", round(oof_accuracy, 4))

    cm = confusion_matrix(y, predictions, labels=[0, 1])

    print("\nMatrice de confusion :")
    print(cm)

    report = classification_report(
        y,
        predictions,
        target_names=["sMCI", "pMCI"],
        zero_division=0
    )

    print("\nRapport de classification :")
    print(report)

    mlflow.log_metrics({
        "oof_auroc": oof_auc,
        "oof_accuracy": oof_accuracy
    })

    # =================================================
    # SAUVEGARDE DES RÉSULTATS
    # =================================================

    fold_results = pd.DataFrame({
        "fold": np.arange(1, N_SPLITS + 1),
        "auroc": auroc_scores,
        "accuracy": accuracy_scores
    })

    fold_results.to_csv(
        OUT_DIR / "cv_fold_results.csv",
        index=False
    )

    pred_df = metadata.copy()
    pred_df["probability_pMCI"] = probabilities
    pred_df["prediction"] = predictions

    pred_df.to_csv(
        OUT_DIR / "oof_predictions.csv",
        index=False
    )

    pd.DataFrame(
        cm,
        index=["true_sMCI", "true_pMCI"],
        columns=["pred_sMCI", "pred_pMCI"]
    ).to_csv(OUT_DIR / "confusion_matrix.csv")

    with open(OUT_DIR / "classification_report.txt", "w") as f:
        f.write(report)

    summary = {
        "model": "MedicalNet ResNet18 3D frozen + Logistic Regression",
        "patients": int(len(y)),
        "features": int(X.shape[1]),
        "cv_folds": N_SPLITS,
        "mean_auroc": mean_auc,
        "std_auroc": std_auc,
        "mean_accuracy": mean_acc,
        "std_accuracy": std_acc,
        "oof_auroc": oof_auc,
        "oof_accuracy": oof_accuracy
    }

    with open(OUT_DIR / "cv_summary.json", "w") as f:
        json.dump(summary, f, indent=4)

    # =================================================
    # LOGGING DES ARTEFACTS MLFLOW
    # =================================================

    mlflow.log_artifacts(str(OUT_DIR), artifact_path="results")

    print("\n========== MLFLOW ==========")
    print("Experiment :", MLFLOW_EXPERIMENT_NAME)
    print("Tracking :", MLFLOW_TRACKING_URI)

print("\n========== TERMINÉ ==========")
print("Résultats sauvegardés dans :", OUT_DIR)
