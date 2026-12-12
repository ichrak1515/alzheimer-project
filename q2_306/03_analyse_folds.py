
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    balanced_accuracy_score,
    confusion_matrix,
)

# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
Q2_ROOT = PROJECT_ROOT / "q2_306"
RESULTS_DIR = Q2_ROOT / "results"

LEVELS = ["A2", "A3", "A4", "A5"]

OUTPUT_FOLD = RESULTS_DIR / "nested_stacking_fold_metrics.csv"
OUTPUT_SUMMARY = RESULTS_DIR / "nested_stacking_fold_summary.csv"

# ============================================================
# CALCUL DES METRIQUES
# ============================================================

def calculate_metrics(df):

    y_true = df["target_real"].astype(int)
    y_prob = df["probability_pMCI"].astype(float)
    y_pred = df["prediction"].astype(int)

    auc = roc_auc_score(y_true, y_prob)

    accuracy = accuracy_score(y_true, y_pred)

    precision = precision_score(
        y_true, y_pred, zero_division=0
    )

    sensitivity = recall_score(
        y_true, y_pred, zero_division=0
    )

    f1 = f1_score(
        y_true, y_pred, zero_division=0
    )

    tn, fp, fn, tp = confusion_matrix(
        y_true, y_pred, labels=[0, 1]
    ).ravel()

    specificity = tn / (tn + fp) if (tn + fp) else 0

    balanced_accuracy = balanced_accuracy_score(
        y_true, y_pred
    )

    return {
        "roc_auc": auc,
        "accuracy": accuracy,
        "precision": precision,
        "sensitivity": sensitivity,
        "specificity": specificity,
        "f1": f1,
        "balanced_accuracy": balanced_accuracy,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "TP": tp,
        "n_patients": len(df),
    }

# ============================================================
# ANALYSE DES 26 COMBINAISONS
# ============================================================

def main():

    print("=" * 70)
    print("ANALYSE DES PERFORMANCES PAR FOLD")
    print("=" * 70)

    fold_results = []

    for level in LEVELS:

        level_dir = Q2_ROOT / level

        if not level_dir.exists():
            print(f"Dossier absent : {level_dir}")
            continue

        for combo_dir in sorted(level_dir.iterdir()):

            if not combo_dir.is_dir():
                continue

            csv_path = combo_dir / "nested_stacking_oof.csv"

            if not csv_path.exists():
                print(f"Fichier absent : {csv_path}")
                continue

            df = pd.read_csv(csv_path)

            required_columns = {
                "PTID",
                "target_real",
                "outer_fold",
                "probability_pMCI",
                "prediction",
            }

            if not required_columns.issubset(df.columns):
                print(f"Colonnes manquantes : {csv_path}")
                continue

            combination = combo_dir.name

            for fold, fold_df in df.groupby("outer_fold"):

                metrics = calculate_metrics(fold_df)

                fold_results.append({
                    "level": level,
                    "combination": combination,
                    "outer_fold": int(fold),
                    **metrics,
                })

            print(f"Analyse terminée : {level}/{combination}")

    if not fold_results:
        raise RuntimeError(
            "Aucun fichier OOF valide n'a été trouvé."
        )

    # ========================================================
    # EXPORT DES METRIQUES PAR FOLD
    # ========================================================

    fold_metrics = pd.DataFrame(fold_results)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    fold_metrics.to_csv(
        OUTPUT_FOLD,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # MOYENNE ET ECART-TYPE SUR LES 5 FOLDS
    # ========================================================

    metric_columns = [
        "roc_auc",
        "accuracy",
        "precision",
        "sensitivity",
        "specificity",
        "f1",
        "balanced_accuracy",
    ]

    summary = (
        fold_metrics
        .groupby(["level", "combination"])[metric_columns]
        .agg(["mean", "std"])
    )

    summary.columns = [
        f"{metric}_{stat}"
        for metric, stat in summary.columns
    ]

    summary = summary.reset_index()

    summary["n_folds"] = (
        fold_metrics
        .groupby(["level", "combination"])["outer_fold"]
        .nunique()
        .values
    )

    summary = summary.sort_values(
        by="roc_auc_mean",
        ascending=False,
    )

    summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
        encoding="utf-8-sig",
    )

    # ========================================================
    # AFFICHAGE DES RESULTATS
    # ========================================================

    print("\n" + "=" * 70)
    print("TOP 10 - ROC-AUC MOYENNE")
    print("=" * 70)

    print(
        summary[
            [
                "level",
                "combination",
                "roc_auc_mean",
                "roc_auc_std",
                "f1_mean",
                "f1_std",
                "n_folds",
            ]
        ].head(10).to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("MEILLEURES COMBINAISONS A4 ET A5")
    print("=" * 70)

    print(
        summary[
            summary["level"].isin(["A4", "A5"])
        ][
            [
                "level",
                "combination",
                "roc_auc_mean",
                "roc_auc_std",
                "f1_mean",
                "f1_std",
            ]
        ].to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("EXPORTS TERMINES")
    print("=" * 70)

    print(f"Metriques par fold : {OUTPUT_FOLD}")
    print(f"Resume des 5 folds : {OUTPUT_SUMMARY}")
    print(f"Nombre de combinaisons : {summary.shape[0]}")

    if summary["n_folds"].eq(5).all() and len(summary) == 26:
        print("\nCONTROLE : 26 combinaisons avec 5 folds chacune.")
    else:
        print("\nATTENTION : vérifier le nombre de combinaisons ou de folds.")

if __name__ == "__main__":
    main()