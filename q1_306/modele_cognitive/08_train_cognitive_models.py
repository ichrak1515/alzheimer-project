
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

# ==================================================
# 1. PATHS
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

COGNITIVE_FILE = (
    PROJECT_ROOT / "outputs" / "cognitive_audit"
    / "cognitive_baseline_306.csv"
)

COHORT_FILE = (
    PROJECT_ROOT / "data" / "processed"
    / "cohort_final_306.csv"
)

OUTPUT_DIR = Path(__file__).resolve().parent / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==================================================
# 2. LOAD AND PREPARE DATA
# ==================================================

FEATURES = [
    "ADAS_TOTSCORE",
    "ADAS_TOTAL13",
    "CDR_CDGLOBAL",
    "CDR_CDRSB",
    "MMSE_MMSCORE",
]

cognitive = pd.read_csv(COGNITIVE_FILE)
cohort = pd.read_csv(COHORT_FILE)

cognitive["PTID"] = cognitive["PTID"].astype("string").str.strip()
cohort["PTID"] = cohort["PTID"].astype("string").str.strip()

if cognitive["PTID"].duplicated().any():
    raise ValueError("Doublons PTID dans le fichier cognitif.")

if cohort["PTID"].duplicated().any():
    raise ValueError("Doublons PTID dans la cohorte.")

df = cognitive.merge(
    cohort[["PTID", "target", "label"]],
    on="PTID",
    how="left",
    validate="one_to_one",
)

if len(df) != 306:
    raise ValueError(f"Nombre de patients inattendu : {len(df)}")

if df["target"].isna().any():
    raise ValueError("Des patients n'ont pas de target.")

if df["label"].isna().any():
    raise ValueError("Des patients n'ont pas de label.")

if not (df.loc[df["target"] == 0, "label"] == "sMCI").all():
    raise ValueError("Incohérence target=0 / sMCI.")

if not (df.loc[df["target"] == 1, "label"] == "pMCI").all():
    raise ValueError("Incohérence target=1 / pMCI.")

X = df[FEATURES].apply(pd.to_numeric, errors="coerce")
y = df["target"].astype(int)

if X.isna().any().any():
    raise ValueError("Valeurs manquantes ou non numériques dans les features.")

if not np.isfinite(X.to_numpy()).all():
    raise ValueError("Valeurs infinies détectées dans les features.")

print("=" * 60)
print("DATASET COGNITIF")
print("=" * 60)
print("Patients :", len(df))
print("\nRépartition des classes :")
print(y.value_counts().sort_index())

# ==================================================
# 3. DEFINE MODELS
# ==================================================

models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42,
        )),
    ]),

    "RandomForest": Pipeline([
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ]),
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

# ==================================================
# 4. CROSS VALIDATION + OOF PREDICTIONS
# ==================================================

summary_results = []
all_oof_predictions = {}

for model_name, model in models.items():

    print("\n" + "=" * 60)
    print("MODELE :", model_name)
    print("=" * 60)

    oof_proba = np.zeros(len(X))
    oof_pred = np.zeros(len(X), dtype=int)

    fold_results = []

    for fold, (train_idx, val_idx) in enumerate(
        cv.split(X, y), start=1
    ):

        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model.fit(X_train, y_train)

        probabilities = model.predict_proba(X_val)[:, 1]
        predictions = (probabilities >= 0.5).astype(int)

        oof_proba[val_idx] = probabilities
        oof_pred[val_idx] = predictions

        fold_auc = roc_auc_score(y_val, probabilities)

        fold_results.append({
            "model": model_name,
            "fold": fold,
            "roc_auc": fold_auc,
            "accuracy": accuracy_score(y_val, predictions),
            "precision": precision_score(
                y_val, predictions, zero_division=0
            ),
            "recall": recall_score(y_val, predictions),
            "f1": f1_score(y_val, predictions),
        })

        print(f"Fold {fold} - ROC-AUC : {fold_auc:.4f}")

    # Métriques OOF globales
    tn, fp, fn, tp = confusion_matrix(
        y, oof_pred, labels=[0, 1]
    ).ravel()

    sensitivity = tp / (tp + fn) if (tp + fn) else 0
    specificity = tn / (tn + fp) if (tn + fp) else 0

    metrics = {
        "model": model_name,
        "accuracy": accuracy_score(y, oof_pred),
        "precision": precision_score(
            y, oof_pred, zero_division=0
        ),
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1_score(y, oof_pred),
        "roc_auc": roc_auc_score(y, oof_proba),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    summary_results.append(metrics)

    all_oof_predictions[model_name] = {
        "probability": oof_proba,
        "prediction": oof_pred,
    }

    print("\nRésultats OOF :")
    for metric, value in metrics.items():
        if metric != "model":
            print(f"{metric.upper():15s}: {value:.4f}" if isinstance(value, float)
                  else f"{metric.upper():15s}: {value}")

    print("\nMatrice de confusion :")
    print(np.array([[tn, fp], [fn, tp]]))

    # Sauvegarde des résultats par fold
    pd.DataFrame(fold_results).to_csv(
        OUTPUT_DIR / f"{model_name}_fold_results.csv",
        index=False,
    )

    # Sauvegarde des prédictions OOF
    predictions_df = pd.DataFrame({
        "PTID": df["PTID"],
        "target_real": y,
        "target_predicted": oof_pred,
        "probability_pMCI": oof_proba,
    })

    predictions_df["correct"] = (
        predictions_df["target_real"]
        == predictions_df["target_predicted"]
    )

    predictions_df.to_csv(
        OUTPUT_DIR / f"{model_name}_oof_predictions.csv",
        index=False,
    )

    # Patients mal classés
    errors = predictions_df[
        predictions_df["correct"] == False
    ]

    errors.to_csv(
        OUTPUT_DIR / f"{model_name}_misclassified_patients.csv",
        index=False,
    )

    print("\nPatients mal classés :", len(errors))

# ==================================================
# 5. SAVE MODEL COMPARISON
# ==================================================

summary_df = pd.DataFrame(summary_results)

summary_df.to_csv(
    OUTPUT_DIR / "cognitive_model_comparison_oof.csv",
    index=False,
)

print("\n" + "=" * 60)
print("COMPARAISON FINALE OOF")
print("=" * 60)
print(summary_df.to_string(index=False))

# ==================================================
# 6. ROC CURVE
# ==================================================

plt.figure(figsize=(8, 6))

for model_name, predictions in all_oof_predictions.items():

    fpr, tpr, _ = roc_curve(
        y, predictions["probability"]
    )

    auc = roc_auc_score(y, predictions["probability"])

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc:.3f})",
    )

plt.plot([0, 1], [0, 1], linestyle="--", label="Hasard")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Courbes ROC - Modèles cognitifs (OOF)")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "cognitive_roc_curves.png",
    dpi=300,
)

plt.close()

print("\nCourbe ROC enregistrée.")

print("\nTous les résultats sont enregistrés dans :")
print(OUTPUT_DIR)
