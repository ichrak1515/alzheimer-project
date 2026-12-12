
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_validate, cross_val_predict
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_FILE = (
    PROJECT_ROOT
    / "q1_306/modele_genetique/results"
    / "genetic_dataset_306.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "q1_306/modele_genetique/results"
)

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ============================================================
# CHARGEMENT
# ============================================================

print("=" * 65)
print("ENTRAINEMENT DES MODELES GENETIQUES APOE")
print("=" * 65)

df = pd.read_csv(DATA_FILE)

X_target = df["target"].astype(int)

print("\nPatients :", len(df))
print("\nRépartition des classes :")
print(X_target.value_counts().sort_index())

# ============================================================
# VALIDATION CROISEE
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

scoring = [
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc"
]

# ============================================================
# REPRESENTATIONS GENETIQUES
# ============================================================

representations = {
    "APOE4_CARRIER": {
        "columns": ["APOE4_CARRIER"],
        "categorical": False
    },
    "APOE4_DOSE": {
        "columns": ["APOE4_DOSE"],
        "categorical": False
    },
    "GENOTYPE": {
        "columns": ["GENOTYPE"],
        "categorical": True
    }
}

models = {
    "LogisticRegression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=300,
        max_depth=3,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
}

cv_results = []
oof_results = []

# ============================================================
# ENTRAINEMENT
# ============================================================

for representation, config in representations.items():

    print("\n" + "=" * 65)
    print(f"REPRESENTATION : {representation}")
    print("=" * 65)

    X = df[config["columns"]].copy()

    if config["categorical"]:
        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "cat",
                    OneHotEncoder(handle_unknown="ignore"),
                    config["columns"]
                )
            ]
        )
    else:
        preprocessing = ColumnTransformer(
            transformers=[
                (
                    "num",
                    StandardScaler(),
                    config["columns"]
                )
            ]
        )

    for model_name, model in models.items():

        print(f"\nMODELE : {model_name}")

        pipeline = Pipeline([
            ("preprocessing", preprocessing),
            ("model", model)
        ])

        # Validation croisée
        scores = cross_validate(
            pipeline,
            X,
            X_target,
            cv=cv,
            scoring=scoring,
            n_jobs=-1
        )

        result = {
            "representation": representation,
            "model": model_name
        }

        print("\nMétriques CV :")

        for metric in scoring:
            values = scores[f"test_{metric}"]

            result[f"{metric}_mean"] = values.mean()
            result[f"{metric}_std"] = values.std()

            print(
                f"{metric}: "
                f"{values.mean():.4f} "
                f"+/- {values.std():.4f}"
            )

        cv_results.append(result)

        # Prédictions Out-of-Fold
        y_proba = cross_val_predict(
            pipeline,
            X,
            X_target,
            cv=cv,
            method="predict_proba",
            n_jobs=-1
        )[:, 1]

        y_pred = (y_proba >= 0.5).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            X_target,
            y_pred,
            labels=[0, 1]
        ).ravel()

        oof = {
            "representation": representation,
            "model": model_name,
            "accuracy": accuracy_score(X_target, y_pred),
            "precision": precision_score(
                X_target, y_pred, zero_division=0
            ),
            "sensitivity": recall_score(
                X_target, y_pred, zero_division=0
            ),
            "specificity": tn / (tn + fp),
            "f1": f1_score(
                X_target, y_pred, zero_division=0
            ),
            "roc_auc": roc_auc_score(X_target, y_proba),
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        }

        oof_results.append(oof)

        print("\nRésultats OOF :")
        for key, value in oof.items():
            if key not in ["representation", "model"]:
                print(f"{key}: {value:.4f}" if isinstance(value, float)
                      else f"{key}: {value}")

# ============================================================
# SAUVEGARDE
# ============================================================

cv_df = pd.DataFrame(cv_results)
oof_df = pd.DataFrame(oof_results)

cv_df.to_csv(
    OUTPUT_DIR / "genetic_cv_results.csv",
    index=False
)

oof_df.to_csv(
    OUTPUT_DIR / "genetic_oof_results.csv",
    index=False
)

print("\n" + "=" * 65)
print("COMPARAISON FINALE - OOF ROC-AUC")
print("=" * 65)

print(
    oof_df[
        ["representation", "model", "roc_auc", "accuracy"]
    ].sort_values("roc_auc", ascending=False).to_string(index=False)
)

print("\nRésultats enregistrés dans :", OUTPUT_DIR)

print("\n" + "=" * 65)
print("ENTRAINEMENT GENETIQUE TERMINE")
print("=" * 65)
