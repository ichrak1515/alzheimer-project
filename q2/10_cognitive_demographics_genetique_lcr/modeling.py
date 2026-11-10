"""RQ2 : cognition + démographie + génétique + LCR."""

import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
Q1_DIR = PROJECT_ROOT / "q1"

sys.path.insert(0, str(Q1_DIR / "_shared"))

from cohort import load_cohort
from evaluation import cross_validate

# Modalités de Q1 à fusionner : (nom, dossier). Les colonnes sont lues
# directement dans chaque features.csv (aucun nom de variable écrit à la main).
MODALITIES = [
    ("cognition", "01_cognitive"),
    ("demographie", "02_demographics"),
    ("genetique", "03_genetique"),
    ("lcr", "04_biomarqueurs_lcr"),
]

RESULTS_DIR = HERE / "results"


def load_features(folder):
    path = Q1_DIR / folder / "data" / "features.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Fichier absent : {path}\n"
            "Exécute d'abord le preprocessing.py de Q1."
        )
    features = pd.read_csv(path)
    if "RID" not in features.columns:
        raise ValueError(f"Colonne RID absente : {path}")
    if features["RID"].duplicated().any():
        raise ValueError(f"RID dupliqués dans {path}")
    return features


def main():
    print("=" * 60)
    print("RQ2 — COGNITION + DÉMOGRAPHIE + GÉNÉTIQUE + LCR")
    print("=" * 60)

    # Les 94 patients de Q1 : on n'en retire aucun, les manquants
    # sont imputés dans la validation croisée (comme dans q1)
    cohort = load_cohort()[["RID", "target"]]
    df = cohort.copy()

    feature_cols = []
    for label, folder in MODALITIES:
        features = load_features(folder)
        cols = [c for c in features.columns if c != "RID"]
        if not cols:
            raise ValueError(f"Aucune variable dans {folder}")

        duplicates = set(cols) & set(feature_cols)
        if duplicates:
            raise ValueError(f"Colonnes communes aux modalités : {sorted(duplicates)}")

        df = df.merge(features, on="RID", how="left")
        feature_cols += cols

        n_cov = df[cols].notna().any(axis=1).sum()
        print(f"Couverture {label:<12s} : {n_cov}/{len(cohort)}   {cols}")

    # Garde-fou : même population que q1
    if len(df) != len(cohort):
        raise ValueError(f"n={len(df)} au lieu de {len(cohort)}")

    X = df[feature_cols]
    y = df["target"].astype(int).to_numpy()

    print(f"\nPatients : {len(df)}")
    print(f"Convertisseurs : {int(y.sum())}")
    print(f"Patients stables : {int((y == 0).sum())}")
    print(f"Variables ({len(feature_cols)}) : {feature_cols}")

    res = cross_validate(X, y)
    res.insert(0, "combination", "cognitive+demographics+genetic+lcr")
    res.insert(1, "n", len(df))
    res.insert(2, "n_pos", int(y.sum()))
    res.insert(3, "n_features", len(feature_cols))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "cognitive_demographics_genetique_lcr_results.csv"
    res.to_csv(output, index=False)

    print("\nRésultats :")
    print(res.to_string(index=False))
    print(f"\nFichier sauvegardé : {output}")


if __name__ == "__main__":
    main()