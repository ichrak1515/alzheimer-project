
from pathlib import Path
import pandas as pd
from sklearn.metrics import roc_auc_score

# ============================================================
# 1. CHEMINS DU PROJET
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PRED_PATH = (
    PROJECT_ROOT
    / "outputs"
    / "resnet18_2d_augmented"
    / "test_predictions_patient_level.csv"
)

COHORT_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "resnet_cohort_audit.csv"
)

if not PRED_PATH.exists():
    raise FileNotFoundError(
        f"Fichier de prédictions introuvable : {PRED_PATH}"
    )

if not COHORT_PATH.exists():
    raise FileNotFoundError(
        f"Cohorte introuvable : {COHORT_PATH}"
    )

# ============================================================
# 2. CHARGEMENT DES DONNEES
# ============================================================

pred = pd.read_csv(PRED_PATH)
cohort = pd.read_csv(COHORT_PATH)

required_pred = [
    "PTID",
    "target_true",
    "probability_pMCI"
]

required_cohort = [
    "PTID",
    "target",
    "label"
]

for col in required_pred:
    if col not in pred.columns:
        raise ValueError(
            f"Colonne absente des prédictions : {col}"
        )

for col in required_cohort:
    if col not in cohort.columns:
        raise ValueError(
            f"Colonne absente de la cohorte : {col}"
        )

if pred.empty:
    raise ValueError("Le fichier de prédictions est vide.")

print("\n========== PREDICTIONS ==========")
print(pred.head(10).to_string(index=False))

print("\n========== DISTRIBUTION ==========")
print(pred["probability_pMCI"].describe())

# ============================================================
# 3. PROBABILITES PAR CLASSE REELLE
# ============================================================

print("\n========== PROBABILITÉS PAR CLASSE RÉELLE ==========")

for label, name in [(0, "sMCI"), (1, "pMCI")]:
    values = pred.loc[
        pred["target_true"] == label,
        "probability_pMCI"
    ]

    print(f"\n{name} :")
    print("Nombre :", len(values))
    print("Moyenne :", values.mean())
    print("Médiane :", values.median())
    print("Min :", values.min())
    print("Max :", values.max())

# ============================================================
# 4. AUDIT AUROC
# ============================================================

y = pred["target_true"]
p = pred["probability_pMCI"]

valid = y.notna() & p.notna()
y_valid = y[valid]
p_valid = p[valid]

print("\n========== AUROC ==========")

if y_valid.nunique() == 2:
    print(
        "AUROC normale :",
        roc_auc_score(y_valid, p_valid)
    )

    print(
        "AUROC inversée (diagnostic uniquement) :",
        roc_auc_score(y_valid, 1 - p_valid)
    )
else:
    print(
        "AUROC impossible : une seule classe est présente."
    )

# ============================================================
# 5. VERIFICATION DES LABELS
# ============================================================

print("\n========== VERIFICATION LABELS ==========")

cohort_ref = cohort[
    ["PTID", "target", "label"]
].copy()

cohort_ref = cohort_ref.rename(
    columns={"target": "target_cohort"}
)

if cohort_ref["PTID"].duplicated().any():
    raise ValueError(
        "Attention : plusieurs lignes avec le même PTID "
        "dans la cohorte."
    )

merged = pred.merge(
    cohort_ref,
    on="PTID",
    how="left",
    validate="many_to_one"
)

print("Nombre de patients :", len(merged))
print(
    "Labels manquants :",
    merged["target_cohort"].isna().sum()
)

if merged["target_cohort"].notna().all():

    disagreements = (
        merged["target_true"] != merged["target_cohort"]
    ).sum()

    print("Désaccords entre labels :", disagreements)

    print("\nComparaison des labels :")
    print(
        merged[
            ["PTID", "target_true", "target_cohort", "label"]
        ].to_string(index=False)
    )

# ============================================================
# 6. DISTRIBUTION DES LABELS DANS LA COHORTE
# ============================================================

print("\n========== DISTRIBUTION DE LA COHORTE ==========")

print(
    cohort.groupby(["target", "label"])
    .size()
    .to_string()
)

print("\n========== AUDIT TERMINE ==========")
