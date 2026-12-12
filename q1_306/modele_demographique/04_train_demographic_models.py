
from pathlib import Path
import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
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
    classification_report,
)

# ============================================================
# 1. PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent

DATA_FILE = SCRIPT_DIR / "results" / "demographic_baseline_306.csv"
COHORT_FILE = PROJECT_ROOT / "data" / "processed" / "cohort_final_306.csv"

OUTPUT_DIR = SCRIPT_DIR / "results" / "models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# 2. LOAD DATA
# ============================================================

df = pd.read_csv(DATA_FILE)
cohort = pd.read_csv(COHORT_FILE)

df["PTID"] = df["PTID"].astype(str).str.strip()
cohort["PTID"] = cohort["PTID"].astype(str).str.strip()

df = df.merge(
    cohort[["PTID", "target"]],
    on="PTID",
    how="inner",
    validate="one_to_one",
)

print("=" * 65)
print("ENTRAINEMENT MODELES DEMOGRAPHIQUES")
print("=" * 65)

print("Patients :", len(df))
print("\nRépartition des classes :")
print(df["target"].value_counts().sort_index())

# ============================================================
# 3. FEATURES
# ============================================================

# PTID, VISDATE et PHASE ne sont pas des variables prédictives.
# Les variables linguistiques sont exclues initialement :
# elles sont presque constantes dans cette cohorte.

numeric_features = [
    "AGE",
    "PTEDUCAT",
]

categorical_features = [
    "PTGENDER",
    "PTMARRY",
    "PTETHCAT",
    "PTRACCAT",
    "PTHAND",
    "PTHOME",
]

features = numeric_features + categorical_features

X = df[features].copy()
y = df["target"].astype(int)

# Convertir les variables catégorielles en chaînes
for col in categorical_features:
    X[col] = X[col].astype("string")

# ============================================================
# 4. PREPROCESSING
# ============================================================

numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor_lr = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

preprocessor_rf = ColumnTransformer(transformers=[
    ("num", SimpleImputer(strategy="median"), numeric_features),
    ("cat", categorical_transformer, categorical_features),
])

# ============================================================
# 5. MODELS
# ============================================================

models = {
    "LogisticRegression": Pipeline(steps=[
        ("preprocessor", preprocessor_lr),
        ("classifier", LogisticRegression(
            class_weight="balanced",
            max_iter=2000,
            random_state=42,
        )),
    ]),

    "RandomForest": Pipeline(steps=[
        ("preprocessor", preprocessor_rf),
        ("classifier", RandomForestClassifier(
            n_estimators=300,
            min_samples_split=5,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ]),
}

# ============================================================
# 6. CROSS VALIDATION
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42,
)

scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
]

comparison = []
oof_results = {}

for name, model in models.items():

    print("\n" + "=" * 65)
    print("MODELE :", name)
    print("=" * 65)

    scores = cross_validate(
        model,
        X,
        y,
        cv=cv,
        scoring=scoring,
        n_jobs=-1,
        return_train_score=False,
    )

    for metric in scoring:
        values = scores[f"test_{metric}"]
        print(
            f"{metric.upper():12s}: "
            f"{values.mean():.4f} ± {values.std():.4f}"
        )

    # Prédictions OOF
    probabilities = cross_val_predict(
        model,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=-1,
    )[:, 1]

    predictions = (probabilities >= 0.5).astype(int)

    # Métriques OOF
    cm = confusion_matrix(y, predictions, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    result = {
        "model": name,
        "accuracy": accuracy_score(y, predictions),
        "precision": precision_score(y, predictions, zero_division=0),
        "sensitivity": recall_score(y, predictions, zero_division=0),
        "specificity": specificity,
        "f1": f1_score(y, predictions, zero_division=0),
        "roc_auc": roc_auc_score(y, probabilities),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }

    comparison.append(result)

    print("\nRésultats OOF :")
    for metric, value in result.items():
        if metric != "model":
            print(f"{metric:15s}: {value:.4f}" if isinstance(value, float)
                  else f"{metric:15s}: {value}")

    print("\nMatrice de confusion :")
    print(cm)

    print("\nClassification report :")
    print(classification_report(y, predictions, zero_division=0))

    # Sauvegarde des prédictions
    patient_predictions = df[["PTID", "target"]].copy()
    patient_predictions["probability_pMCI"] = probabilities
    patient_predictions["prediction"] = predictions
    patient_predictions["correct"] = (
        patient_predictions["target"] == predictions
    )

    patient_predictions.to_csv(
        OUTPUT_DIR / f"{name}_oof_predictions.csv",
        index=False,
    )

    patient_predictions[
        ~patient_predictions["correct"]
    ].to_csv(
        OUTPUT_DIR / f"{name}_misclassified_patients.csv",
        index=False,
    )

    oof_results[name] = {
        "probabilities": probabilities,
        "predictions": predictions,
        "confusion_matrix": cm,
    }

# ============================================================
# 7. SAVE COMPARISON
# ============================================================

comparison_df = pd.DataFrame(comparison)

comparison_df.to_csv(
    OUTPUT_DIR / "demographic_model_comparison_oof.csv",
    index=False,
)

print("\n" + "=" * 65)
print("COMPARAISON FINALE OOF")
print("=" * 65)
print(comparison_df.to_string(index=False))

print("\nRésultats enregistrés dans :", OUTPUT_DIR)
