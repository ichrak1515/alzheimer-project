
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)


# ============================================================
# CHEMINS
# ============================================================

ROOT = Path(__file__).resolve().parent

DATA_PATH = ROOT / "results" / "biomarkers_dataset_306.csv"
OUTPUT_DIR = ROOT / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURES = ["ABETA42", "TAU", "PTAU"]

RANDOM_STATE = 42
N_SPLITS = 5


# ============================================================
# CHARGEMENT
# ============================================================

print("=" * 70)
print("ENTRAINEMENT DES MODELES BIOLOGIQUES")
print("=" * 70)

df = pd.read_csv(DATA_PATH)

X = df[FEATURES]
y = df["target"]

if df["PTID"].duplicated().any():
    raise ValueError("Doublons PTID détectés.")

if X.isna().any().any():
    raise ValueError("Valeurs manquantes détectées.")

print("\nPatients :", len(df))
print("Variables :", FEATURES)
print("\nRépartition des classes :")
print(y.value_counts().sort_index())


# ============================================================
# MODELES
# ============================================================

models = {
    "LogisticRegression": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "RandomForest": RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_split=2,
        min_samples_leaf=1,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
}


# ============================================================
# VALIDATION CROISEE
# ============================================================

cv = StratifiedKFold(
    n_splits=N_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

scoring = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc"
}

cv_results = []
oof_results = []
oof_predictions = []

print("\n" + "=" * 70)
print("VALIDATION CROISEE")
print("=" * 70)

for model_name, model in models.items():

    print(f"\nMODELE : {model_name}")

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False
    )

    row = {"model": model_name}

    for metric in scoring:
        values = scores[f"test_{metric}"]
        row[f"{metric}_mean"] = values.mean()
        row[f"{metric}_std"] = values.std()

    cv_results.append(row)

    for fold, auc in enumerate(scores["test_roc_auc"], start=1):
        print(f"Fold {fold} - ROC-AUC : {auc:.4f}")

    print(
        f"AUC CV moyenne : "
        f"{row['roc_auc_mean']:.4f} "
        f"+/- {row['roc_auc_std']:.4f}"
    )

    # --------------------------------------------------------
    # PREDICTIONS OOF MANUELLES
    # --------------------------------------------------------

    probabilities = np.full(len(df), np.nan)
    folds = np.full(len(df), -1)

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), start=1):

        X_train = X.iloc[train_idx]
        X_test = X.iloc[test_idx]

        y_train = y.iloc[train_idx]

        model.fit(X_train, y_train)

        probas = model.predict_proba(X_test)[:, 1]

        probabilities[test_idx] = probas
        folds[test_idx] = fold

    if np.isnan(probabilities).any():
        raise ValueError("Certaines prédictions OOF sont manquantes.")

    predictions = (probabilities >= 0.5).astype(int)

    auc_oof = roc_auc_score(y, probabilities)
    accuracy = accuracy_score(y, predictions)
    precision = precision_score(y, predictions, zero_division=0)
    recall = recall_score(y, predictions, zero_division=0)
    specificity = recall_score(
        y,
        predictions,
        pos_label=0,
        zero_division=0
    )
    f1 = f1_score(y, predictions, zero_division=0)

    tn, fp, fn, tp = confusion_matrix(
        y, predictions, labels=[0, 1]
    ).ravel()

    oof_results.append({
        "model": model_name,
        "roc_auc": auc_oof,
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": recall,
        "specificity": specificity,
        "f1": f1,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    })

    print("\nRésultats OOF :")
    print(f"ROC-AUC     : {auc_oof:.4f}")
    print(f"Accuracy    : {accuracy:.4f}")
    print(f"Precision   : {precision:.4f}")
    print(f"Sensibilité : {recall:.4f}")
    print(f"Spécificité : {specificity:.4f}")
    print(f"F1-score    : {f1:.4f}")

    print("\nMatrice de confusion :")
    print(f"TN={tn} | FP={fp}")
    print(f"FN={fn} | TP={tp}")

    # Export des prédictions OOF
    for i in range(len(df)):
        oof_predictions.append({
            "PTID": df.iloc[i]["PTID"],
            "target": int(y.iloc[i]),
            "fold": int(folds[i]),
            "model": model_name,
            "biomarker_oof_probability": float(probabilities[i]),
            "biomarker_oof_prediction": int(predictions[i])
        })


# ============================================================
# EXPORT DES RESULTATS
# ============================================================

cv_df = pd.DataFrame(cv_results)
oof_df = pd.DataFrame(oof_results)
predictions_df = pd.DataFrame(oof_predictions)

cv_df.to_csv(
    OUTPUT_DIR / "biomarkers_cv_results.csv",
    index=False
)

oof_df.to_csv(
    OUTPUT_DIR / "biomarkers_oof_results.csv",
    index=False
)

predictions_df.to_csv(
    OUTPUT_DIR / "biomarkers_oof_predictions.csv",
    index=False
)


# ============================================================
# RESUME
# ============================================================

print("\n" + "=" * 70)
print("COMPARAISON FINALE")
print("=" * 70)

print("\nRésultats CV :")
print(cv_df[["model", "roc_auc_mean", "roc_auc_std"]].to_string(index=False))

print("\nRésultats OOF :")
print(oof_df.to_string(index=False))

print("\nFichiers exportés :")
print("- biomarkers_cv_results.csv")
print("- biomarkers_oof_results.csv")
print("- biomarkers_oof_predictions.csv")

print("\nENTRAINEMENT TERMINE")
