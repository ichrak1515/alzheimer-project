
from pathlib import Path

import pandas as pd

from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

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

OUTPUT_FILE = OUTPUT_DIR / "genetic_oof_predictions.csv"

# ============================================================
# CHARGEMENT
# ============================================================

print("=" * 65)
print("EXPORT DES PREDICTIONS OOF - MODELE GENETIQUE")
print("=" * 65)

df = pd.read_csv(DATA_FILE)

required_columns = [
    "PTID", "target", "APOE4_DOSE"
]

for col in required_columns:
    if col not in df.columns:
        raise ValueError(f"Colonne absente : {col}")

if df["PTID"].duplicated().any():
    raise ValueError("Doublons PTID détectés.")

if df[required_columns].isna().any().any():
    raise ValueError("Valeurs manquantes dans les variables nécessaires.")

X = df[["APOE4_DOSE"]]
y = df["target"].astype(int)

# ============================================================
# VALIDATION CROISEE STRATIFIEE
# ============================================================

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

oof_probability = [None] * len(df)
fold_assignment = [None] * len(df)

print("\nEntraînement des 5 folds...")

for fold, (train_idx, test_idx) in enumerate(
    cv.split(X, y), start=1
):

    X_train = X.iloc[train_idx]
    X_test = X.iloc[test_idx]

    y_train = y.iloc[train_idx]

    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        (
            "model",
            LogisticRegression(
                max_iter=2000,
                class_weight="balanced",
                random_state=42
            )
        )
    ])

    pipeline.fit(X_train, y_train)

    probabilities = pipeline.predict_proba(X_test)[:, 1]

    for idx, probability in zip(test_idx, probabilities):
        oof_probability[idx] = float(probability)
        fold_assignment[idx] = fold

    fold_auc = roc_auc_score(
        y.iloc[test_idx],
        probabilities
    )

    print(
        f"Fold {fold} : "
        f"{len(train_idx)} train / "
        f"{len(test_idx)} test | "
        f"AUC = {fold_auc:.4f}"
    )

# ============================================================
# CONSTRUCTION DU FICHIER OOF
# ============================================================

if any(value is None for value in oof_probability):
    raise ValueError("Certaines probabilités OOF n'ont pas été calculées.")

if any(value is None for value in fold_assignment):
    raise ValueError("Certains patients n'ont pas de fold attribué.")

results = pd.DataFrame({
    "PTID": df["PTID"],
    "target": y,
    "fold": fold_assignment,
    "genetic_oof_probability": oof_probability
})

results["genetic_oof_prediction"] = (
    results["genetic_oof_probability"] >= 0.5
).astype(int)

# ============================================================
# VERIFICATIONS
# ============================================================

print("\nCONTROLES")
print("Nombre de lignes :", len(results))
print("PTID uniques :", results["PTID"].nunique())
print("Valeurs manquantes :")
print(results.isna().sum())

print("\nRépartition des folds :")
print(results["fold"].value_counts().sort_index())

print("\nAUC OOF globale :")
print(
    roc_auc_score(
        results["target"],
        results["genetic_oof_probability"]
    )
)

print("\nAccuracy OOF :")
print(
    accuracy_score(
        results["target"],
        results["genetic_oof_prediction"]
    )
)

assert len(results) == 306
assert results["PTID"].nunique() == 306
assert results["genetic_oof_probability"].between(0, 1).all()
assert results["fold"].between(1, 5).all()
assert results.isna().sum().sum() == 0

# ============================================================
# SAUVEGARDE
# ============================================================

results.to_csv(OUTPUT_FILE, index=False)

print("\n" + "=" * 65)
print("EXPORT OOF TERMINE")
print("=" * 65)
print("Fichier :", OUTPUT_FILE)
print("\nAperçu :")
print(results.head(10).to_string(index=False))
