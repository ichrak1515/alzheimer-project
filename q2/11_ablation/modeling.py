"""RQ2 : ablation des modalités (modèle complet, puis une modalité retirée à la fois)."""

import sys
from pathlib import Path
import pandas as pd

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent.parent
Q1_DIR = PROJECT_ROOT / "q1"

sys.path.insert(0, str(Q1_DIR / "_shared"))

from cohort import load_cohort
from evaluation import cross_validate


# ============================================================
# 1. MODALITÉS (dossiers de Q1)
# ============================================================

MODALITIES = {
    "cognition": "01_cognitive",
    "demographie": "02_demographics",
    "genetique": "03_genetique",
    "lcr": "04_biomarqueurs_lcr",
}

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


# ============================================================
# 2. COHORTE COMMUNE : les 94 patients de Q1, sans filtre
# ============================================================

def prepare_cohort():
    cohort = load_cohort()[["RID", "target"]]
    if cohort["RID"].duplicated().any():
        raise ValueError("RID dupliqués dans la cohorte initiale.")

    df = cohort.copy()
    cols_by_modality = {}
    all_cols = []

    for name, folder in MODALITIES.items():
        features = load_features(folder)
        cols = [c for c in features.columns if c != "RID"]

        duplicates = set(cols) & set(all_cols)
        if duplicates:
            raise ValueError(f"Colonnes communes aux modalités : {sorted(duplicates)}")

        df = df.merge(features, on="RID", how="left")
        cols_by_modality[name] = cols
        all_cols += cols

        n_cov = df[cols].notna().any(axis=1).sum()
        print(f"Couverture {name:<12s} : {n_cov}/{len(cohort)}   {cols}")

    if len(df) != len(cohort):
        raise ValueError(f"n={len(df)} au lieu de {len(cohort)}")

    df = df.sort_values("RID").reset_index(drop=True)
    return df, cols_by_modality


# ============================================================
# 3. ABLATIONS
# ============================================================

def main():
    print("=" * 70)
    print("Q2 — ABLATION DES MODALITÉS")
    print("=" * 70)

    df, cols_by_modality = prepare_cohort()
    y = df["target"].astype(int).to_numpy()

    if len(set(y)) != 2:
        raise ValueError("Les deux classes sont nécessaires.")

    print(f"\nPatients communs : {len(df)}")
    print(f"Convertisseurs : {int((y == 1).sum())}")
    print(f"Patients stables : {int((y == 0).sum())}")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    df[["RID", "target"]].to_csv(RESULTS_DIR / "cohorte_ablation_rids.csv", index=False)

    experiments = {
        "complet": ["cognition", "demographie", "genetique", "lcr"],
        "sans_cognition": ["demographie", "genetique", "lcr"],
        "sans_demographie": ["cognition", "genetique", "lcr"],
        "sans_genetique": ["cognition", "demographie", "lcr"],
        "sans_lcr": ["cognition", "demographie", "genetique"],
    }

    all_results = []
    for experiment, modalities in experiments.items():
        cols = [c for m in modalities for c in cols_by_modality[m]]

        print("\n" + "-" * 70)
        print(f"Expérience : {experiment}")
        print(f"Modalités : {' + '.join(modalities)}")
        print(f"Nombre de variables : {len(cols)}")

        res = cross_validate(df[cols], y)
        res.insert(0, "experience", experiment)
        res.insert(1, "modalites", " + ".join(modalities))
        res["n_patients"] = len(df)
        res["n_variables"] = len(cols)

        print(res.to_string(index=False))
        all_results.append(res)

    final = pd.concat(all_results, ignore_index=True)
    details_path = RESULTS_DIR / "ablation_details.csv"
    final.to_csv(details_path, index=False)

    # Résumé : AUROC moyen ± écart-type, une ligne par expérience
    auroc = final[final["metric"] == "AUROC"].copy()
    auroc["AUROC"] = auroc["mean"].round(3).astype(str) + " ± " + auroc["std"].round(3).astype(str)
    summary = auroc.pivot(index="experience", columns="model", values="AUROC")
    summary = summary.reindex(list(experiments))
    summary_path = RESULTS_DIR / "ablation_summary.csv"
    summary.to_csv(summary_path)

    print("\n" + "=" * 70)
    print("COMPARAISON DES AUROC (moyenne ± écart-type)")
    print("=" * 70)
    print(summary.to_string())

    print(f"\nRID : {RESULTS_DIR / 'cohorte_ablation_rids.csv'}")
    print(f"Détails : {details_path}")
    print(f"Résumé : {summary_path}")


if __name__ == "__main__":
    main()