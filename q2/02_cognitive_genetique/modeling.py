"""RQ2 : cognition + génétique."""

import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
Q1_DIR = PROJECT_ROOT / "q1"

sys.path.insert(0, str(Q1_DIR / "_shared"))

from cohort import load_cohort
from evaluation import cross_validate

# Fichiers produits par les preprocessing.py de Q1
COGNITIVE_FILE = (
    Q1_DIR / "01_cognitive" / "data" / "features.csv"
)
GENETIC_FILE = (
    Q1_DIR / "03_genetique" / "data" / "features.csv"
)

RESULTS_DIR = HERE / "results"


def main():
    # Charger la cohorte et les étiquettes de Q1
    cohort = load_cohort()[["RID", "target"]]

    # Charger les deux modalités
    for path in [COGNITIVE_FILE, GENETIC_FILE]:
        if not path.exists():
            raise FileNotFoundError(
                f"Fichier absent : {path}\n"
                "Exécute d'abord le preprocessing.py de Q1."
            )

    cognitive = pd.read_csv(COGNITIVE_FILE)
    genetic = pd.read_csv(GENETIC_FILE)

    # Vérifier qu'il existe une seule ligne par patient
    for name, features in [
        ("cognitive", cognitive),
        ("genetic", genetic),
    ]:
        if features["RID"].duplicated().any():
            raise ValueError(
                f"RID dupliqués dans les features {name}."
            )

    # Garder les 94 patients de la cohorte : les manquants sont imputés
    # dans la validation croisée (comme dans q1)
    df = cohort.merge(cognitive, on="RID", how="left")
    df = df.merge(genetic, on="RID", how="left")

    cognitive_cols = [c for c in cognitive.columns if c != "RID"]
    genetic_cols = [c for c in genetic.columns if c != "RID"]

    duplicates = set(cognitive_cols) & set(genetic_cols)
    if duplicates:
        raise ValueError(f"Colonnes communes aux modalités : {sorted(duplicates)}")

    feature_cols = cognitive_cols + genetic_cols

    # Garde-fou : même population que q1
    if len(df) != len(cohort):
        raise ValueError(f"n={len(df)} au lieu de {len(cohort)}")

    # Couverture de chaque modalité (patients avec au moins une valeur)
    n_a = df[cognitive_cols].notna().any(axis=1).sum()
    n_b = df[genetic_cols].notna().any(axis=1).sum()
    print(f"Couverture cognitives : {n_a}/{len(df)}")
    print(f"Couverture génétiques : {n_b}/{len(df)}")

    X = df[feature_cols]
    y = df["target"].astype(int).to_numpy()

    print("=" * 60)
    print("RQ2 — COGNITION + GÉNÉTIQUE")
    print("=" * 60)
    print(f"Patients : {len(df)}")
    print(f"Convertisseurs : {int(y.sum())}")
    print(f"Patients stables : {int((y == 0).sum())}")
    print(f"Variables cognitives : {cognitive_cols}")
    print(f"Variables génétiques : {genetic_cols}")

    res = cross_validate(X, y)
    res.insert(0, "combination", "cognitive+genetic")
    res.insert(1, "n", len(df))
    res.insert(2, "n_pos", int(y.sum()))
    res.insert(3, "n_features", len(feature_cols))

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    output = RESULTS_DIR / "cognitive_genetique_results.csv"
    res.to_csv(output, index=False)

    print("\nRésultats :")
    print(res.to_string(index=False))
    print(f"\nFichier sauvegardé : {output}")


if __name__ == "__main__":
    main()