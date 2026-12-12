
from pathlib import Path
from itertools import combinations

import numpy as np
import pandas as pd

from sklearn.base import clone
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    balanced_accuracy_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]
Q1_DIR = ROOT / "q1_306"
Q2_DIR = ROOT / "q2_306"

RANDOM_STATE = 42
OUTER_SPLITS = 5
INNER_SPLITS = 5

MODALITIES = ["MRI", "Cognitive", "Demographic", "Genetic", "Biomarkers"]

for folder in ["A2", "A3", "A4", "A5", "results"]:
    (Q2_DIR / folder).mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CHARGEMENT ET ALIGNEMENT DES DONNEES
# ============================================================

print("=" * 70)
print("CHARGEMENT DES CINQ MODALITES")
print("=" * 70)

# MRI
MRI_DIR = ROOT / "outputs" / "medicalnet_3d_frozen_v2"

X_mri = np.load(MRI_DIR / "features_medicalnet.npy")
y_mri = np.load(MRI_DIR / "labels.npy")

mri_metadata = pd.read_csv(MRI_DIR / "features_metadata.csv")
mri_metadata["PTID"] = mri_metadata["PTID"].astype(str).str.strip()

if len(X_mri) != len(mri_metadata) or len(y_mri) != len(mri_metadata):
    raise ValueError("Dimensions MRI incompatibles.")

# MRI définit l'ordre de référence des patients
reference = mri_metadata[["PTID", "target"]].copy()

if reference["PTID"].duplicated().any():
    raise ValueError("Doublons PTID dans les métadonnées MRI.")

reference["target"] = reference["target"].astype(int)

ptids = reference["PTID"].tolist()
y = reference["target"].to_numpy()

# Autres datasets
cognitive = pd.read_csv(
    ROOT / "outputs" / "cognitive_audit" / "cognitive_baseline_306.csv"
)

demographic = pd.read_csv(
    Q1_DIR / "modele_demographique" / "results" /
    "demographic_baseline_306.csv"
)

genetic = pd.read_csv(
    Q1_DIR / "modele_genetique" / "results" /
    "genetic_dataset_306.csv"
)

biomarkers = pd.read_csv(
    Q1_DIR / "modele_biomarkers" / "results" /
    "biomarkers_dataset_306.csv"
)

datasets = {
    "Cognitive": cognitive,
    "Demographic": demographic,
    "Genetic": genetic,
    "Biomarkers": biomarkers
}

for name, df in datasets.items():
    df["PTID"] = df["PTID"].astype(str).str.strip()

    if df["PTID"].duplicated().any():
        raise ValueError(f"Doublons PTID dans {name}.")

    missing = set(ptids) - set(df["PTID"])

    if missing:
        raise ValueError(
            f"{name} : patients manquants : {sorted(missing)}"
        )

    datasets[name] = df.set_index("PTID").loc[ptids].reset_index()

# Vérification des targets disponibles
for name in ["Genetic", "Biomarkers"]:
    target_values = datasets[name]["target"].astype(int).to_numpy()

    if not np.array_equal(target_values, y):
        raise ValueError(f"Incohérence target dans {name}.")

# Vérification des dimensions
if len(ptids) != 305:
    raise ValueError(f"305 patients attendus, trouvé : {len(ptids)}")

if len(np.unique(y)) != 2:
    raise ValueError("Les deux classes doivent être présentes.")

print("Patients communs :", len(ptids))
print("Distribution des classes :", dict(pd.Series(y).value_counts().sort_index()))
print("MRI :", X_mri.shape)


# ============================================================
# 3. CONSTRUCTION DES MATRICES DE CHAQUE MODALITE
# ============================================================

FEATURES = {
    "Cognitive": [
        "ADAS_TOTSCORE",
        "ADAS_TOTAL13",
        "CDR_CDGLOBAL",
        "CDR_CDRSB",
        "MMSE_MMSCORE"
    ],

    "Demographic": [
        "AGE",
        "PTEDUCAT",
        "PTGENDER",
        "PTMARRY",
        "PTETHCAT",
        "PTRACCAT",
        "PTHAND",
        "PTHOME"
    ],

    "Genetic": ["APOE4_DOSE"],

    "Biomarkers": ["ABETA42", "TAU", "PTAU"]
}

X_data = {"MRI": X_mri}

for name, columns in FEATURES.items():
    missing_columns = set(columns) - set(datasets[name].columns)

    if missing_columns:
        raise ValueError(
            f"Colonnes absentes dans {name} : {missing_columns}"
        )

    X_data[name] = datasets[name][columns].copy()

# Vérification des valeurs manquantes pour les modalités
# dont le modèle Q1 ne prévoit pas d'imputation.
for name in ["Cognitive", "Genetic", "Biomarkers"]:
    if X_data[name].isna().any().any():
        raise ValueError(f"Valeurs manquantes détectées dans {name}.")

if not np.isfinite(X_mri).all():
    raise ValueError("Valeurs non finies dans les features MRI.")

print("\nMatrices des modalités :")

for name, X in X_data.items():
    print(f"{name:15s} : {X.shape}")


# ============================================================
# 4. MODELES DE BASE Q1
# ============================================================

NUMERIC_DEMOGRAPHIC = ["AGE", "PTEDUCAT"]

CATEGORICAL_DEMOGRAPHIC = [
    "PTGENDER",
    "PTMARRY",
    "PTETHCAT",
    "PTRACCAT",
    "PTHAND",
    "PTHOME"
]

demographic_preprocessor = ColumnTransformer([
    (
        "numeric",
        Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]),
        NUMERIC_DEMOGRAPHIC
    ),
    (
        "categorical",
        Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ]),
        CATEGORICAL_DEMOGRAPHIC
    )
])

BASE_MODELS = {
    "MRI": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            C=0.01,
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Cognitive": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Demographic": Pipeline([
        ("preprocessor", demographic_preprocessor),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Genetic": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ]),

    "Biomarkers": Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE
        ))
    ])
}


# ============================================================
# 5. FONCTIONS UTILITAIRES
# ============================================================

def take_rows(X, indices):
    if isinstance(X, pd.DataFrame):
        return X.iloc[indices]

    return X[indices]


def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.5).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    ).ravel()

    return {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "accuracy": accuracy_score(y_true, predictions),
        "balanced_accuracy": balanced_accuracy_score(
            y_true, predictions
        ),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "sensitivity": recall_score(
            y_true, predictions, zero_division=0
        ),
        "specificity": tn / (tn + fp) if (tn + fp) else 0,
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp
    }


# ============================================================
# 6. GENERATION DES 26 COMBINAISONS
# ============================================================

COMBINATIONS = {}

for size in range(2, 6):
    COMBINATIONS[size] = list(combinations(MODALITIES, size))

print("\nNombre de combinaisons :")

for size, combos in COMBINATIONS.items():
    print(f"A{size} : {len(combos)}")

print("TOTAL :", sum(len(v) for v in COMBINATIONS.values()))


# ============================================================
# 7. NESTED STACKING
# ============================================================

outer_cv = StratifiedKFold(
    n_splits=OUTER_SPLITS,
    shuffle=True,
    random_state=RANDOM_STATE
)

# Une prédiction externe par patient et par combinaison
all_predictions = {
    combo: np.full(len(y), np.nan)
    for combos in COMBINATIONS.values()
    for combo in combos
}

outer_fold_ids = np.full(len(y), -1)

print("\n" + "=" * 70)
print("DEBUT DU NESTED STACKING")
print("=" * 70)

for outer_fold, (train_idx, test_idx) in enumerate(
    outer_cv.split(np.zeros(len(y)), y),
    start=1
):

    print("\n" + "-" * 70)
    print(f"OUTER FOLD {outer_fold}/{OUTER_SPLITS}")
    print("-" * 70)

    y_train = y[train_idx]
    y_test = y[test_idx]

    outer_fold_ids[test_idx] = outer_fold

    # --------------------------------------------------------
    # 7.1 Prédictions internes OOF des cinq modalités
    # --------------------------------------------------------

    inner_oof = {
        name: np.full(len(train_idx), np.nan)
        for name in MODALITIES
    }

    outer_test_predictions = {}

    inner_cv = StratifiedKFold(
        n_splits=INNER_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    for modality in MODALITIES:

        print(f"\nModalité : {modality}")

        X_modality = X_data[modality]

        # Prédictions internes
        for inner_train_local, inner_valid_local in inner_cv.split(
            np.zeros(len(train_idx)),
            y_train
        ):

            inner_train_global = train_idx[inner_train_local]
            inner_valid_global = train_idx[inner_valid_local]

            model = clone(BASE_MODELS[modality])

            model.fit(
                take_rows(X_modality, inner_train_global),
                y[inner_train_global]
            )

            probabilities = model.predict_proba(
                take_rows(X_modality, inner_valid_global)
            )[:, 1]

            inner_oof[modality][inner_valid_local] = probabilities

        if np.isnan(inner_oof[modality]).any():
            raise ValueError(
                f"Prédictions internes manquantes : {modality}"
            )

        # Entraînement final sur tout le train externe
        final_base_model = clone(BASE_MODELS[modality])

        final_base_model.fit(
            take_rows(X_modality, train_idx),
            y_train
        )

        # Prédiction sur le test externe
        outer_test_predictions[modality] = (
            final_base_model.predict_proba(
                take_rows(X_modality, test_idx)
            )[:, 1]
        )

    # --------------------------------------------------------
    # 7.2 Entraînement des 26 meta-modeles
    # --------------------------------------------------------

    for size, combos in COMBINATIONS.items():

        print(f"\nCombinaisons A{size}")

        for combo in combos:

            combo_name = "__".join(combo)

            # Matrice d'entraînement du meta-modèle
            meta_X_train = np.column_stack([
                inner_oof[modality]
                for modality in combo
            ])

            # Matrice de test externe
            meta_X_test = np.column_stack([
                outer_test_predictions[modality]
                for modality in combo
            ])

            meta_model = Pipeline([
                ("scaler", StandardScaler()),
                ("model", LogisticRegression(
                    max_iter=2000,
                    class_weight="balanced",
                    random_state=RANDOM_STATE
                ))
            ])

            meta_model.fit(meta_X_train, y_train)

            probabilities = meta_model.predict_proba(
                meta_X_test
            )[:, 1]

            all_predictions[combo][test_idx] = probabilities

            print(f"  {combo_name} : terminé")


# ============================================================
# 8. EVALUATION FINALE DES 26 COMBINAISONS
# ============================================================

print("\n" + "=" * 70)
print("EVALUATION FINALE")
print("=" * 70)

summary = []

for size, combos in COMBINATIONS.items():

    folder = Q2_DIR / f"A{size}"

    for combo in combos:

        combo_name = "__".join(combo)
        probabilities = all_predictions[combo]

        if np.isnan(probabilities).any():
            raise ValueError(
                f"Prédictions externes manquantes : {combo_name}"
            )

        metrics = calculate_metrics(y, probabilities)

        summary.append({
            "level": f"A{size}",
            "combination": combo_name,
            "modalities": len(combo),
            **metrics
        })

        predictions_df = pd.DataFrame({
            "PTID": ptids,
            "target_real": y,
            "outer_fold": outer_fold_ids,
            "probability_pMCI": probabilities,
            "prediction": (probabilities >= 0.5).astype(int)
        })

        output_dir = folder / combo_name
        output_dir.mkdir(parents=True, exist_ok=True)

        predictions_df.to_csv(
            output_dir / "nested_stacking_oof.csv",
            index=False
        )

        print(
            f"{combo_name:55s} "
            f"AUC={metrics['roc_auc']:.4f} "
            f"F1={metrics['f1']:.4f}"
        )


# ============================================================
# 9. EXPORT GLOBAL
# ============================================================

summary_df = pd.DataFrame(summary)

summary_df = summary_df.sort_values(
    "roc_auc",
    ascending=False
)

summary_df.to_csv(
    Q2_DIR / "results" / "nested_stacking_comparison.csv",
    index=False
)

print("\n" + "=" * 70)
print("CLASSEMENT DES COMBINAISONS")
print("=" * 70)

print(
    summary_df[
        ["level", "combination", "roc_auc", "accuracy", "f1"]
    ].to_string(index=False)
)

print("\nMeilleure combinaison :")
print(summary_df.iloc[0].to_string())

print("\nFichier global :")
print(Q2_DIR / "results" / "nested_stacking_comparison.csv")

print("\nNESTED STACKING TERMINE")
