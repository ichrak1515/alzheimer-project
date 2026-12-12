
from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.metrics import roc_auc_score, confusion_matrix

ROOT = Path(__file__).resolve().parents[1]
Q2_DIR = ROOT / "q2_306"

SUMMARY_FILE = Q2_DIR / "results" / "nested_stacking_comparison.csv"

summary = pd.read_csv(SUMMARY_FILE)

print("=" * 70)
print("AUDIT GLOBAL DU NESTED STACKING")
print("=" * 70)

errors = []
audited = []

expected_combinations = {
    "A2": 10,
    "A3": 10,
    "A4": 5,
    "A5": 1
}

# ------------------------------------------------------------
# 1. Vérification du classement global
# ------------------------------------------------------------

print("\n1. CLASSEMENT GLOBAL")

if len(summary) != 26:
    errors.append(f"26 combinaisons attendues, trouvé : {len(summary)}")

if summary["combination"].duplicated().any():
    errors.append("Combinaisons dupliquées dans le classement.")

print("Nombre de combinaisons :", len(summary))
print("Nombre de doublons :", summary["combination"].duplicated().sum())

# ------------------------------------------------------------
# 2. Audit des 26 fichiers OOF
# ------------------------------------------------------------

print("\n2. AUDIT DES FICHIERS OOF")

for level, expected_count in expected_combinations.items():

    folders = [
        p for p in (Q2_DIR / level).iterdir()
        if p.is_dir()
    ]

    if len(folders) != expected_count:
        errors.append(
            f"{level}: {expected_count} dossiers attendus, "
            f"{len(folders)} trouvés."
        )

    for folder in folders:

        file = folder / "nested_stacking_oof.csv"

        if not file.exists():
            errors.append(f"Fichier absent : {file}")
            continue

        df = pd.read_csv(file)

        required = {
            "PTID",
            "target_real",
            "outer_fold",
            "probability_pMCI",
            "prediction"
        }

        if not required.issubset(df.columns):
            errors.append(f"Colonnes incorrectes : {file}")
            continue

        if len(df) != 305:
            errors.append(f"{folder.name}: {len(df)} lignes au lieu de 305.")

        if df["PTID"].nunique() != 305:
            errors.append(f"{folder.name}: PTID manquants ou dupliqués.")

        if df["PTID"].duplicated().any():
            errors.append(f"{folder.name}: doublons PTID.")

        if df.isna().any().any():
            errors.append(f"{folder.name}: valeurs manquantes.")

        if not df["outer_fold"].isin([1, 2, 3, 4, 5]).all():
            errors.append(f"{folder.name}: folds invalides.")

        fold_counts = df["outer_fold"].value_counts()

        if sorted(fold_counts.tolist()) != [61, 61, 61, 61, 61]:
            errors.append(f"{folder.name}: répartition des folds incorrecte.")

        probabilities = df["probability_pMCI"].to_numpy()

        if not np.isfinite(probabilities).all():
            errors.append(f"{folder.name}: probabilités non finies.")

        if ((probabilities < 0) | (probabilities > 1)).any():
            errors.append(f"{folder.name}: probabilités hors [0,1].")

        expected_predictions = (probabilities >= 0.5).astype(int)

        if not np.array_equal(
            expected_predictions,
            df["prediction"].to_numpy()
        ):
            errors.append(f"{folder.name}: prédictions incohérentes.")

        auc = roc_auc_score(
            df["target_real"],
            probabilities
        )

        tn, fp, fn, tp = confusion_matrix(
            df["target_real"],
            df["prediction"],
            labels=[0, 1]
        ).ravel()

        # Comparaison avec le tableau global
        matching = summary[
            summary["combination"] == folder.name
        ]

        if len(matching) != 1:
            errors.append(
                f"{folder.name}: combinaison absente ou dupliquée "
                "dans le classement."
            )
        else:
            reported_auc = matching.iloc[0]["roc_auc"]

            if not np.isclose(auc, reported_auc, atol=1e-8):
                errors.append(
                    f"{folder.name}: AUC différente du classement."
                )

        audited.append({
            "level": level,
            "combination": folder.name,
            "patients": len(df),
            "unique_PTID": df["PTID"].nunique(),
            "folds": len(fold_counts),
            "ROC_AUC_recalculated": auc,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "TP": tp
        })

        print(f"{level}/{folder.name} : OK")

# ------------------------------------------------------------
# 3. Comparaison des identifiants et targets
# ------------------------------------------------------------

print("\n3. COHERENCE DES PATIENTS ET TARGETS")

if audited:

    reference = pd.read_csv(
        Q2_DIR / "A2" / "MRI__Cognitive" /
        "nested_stacking_oof.csv"
    )

    reference = reference.sort_values("PTID").reset_index(drop=True)

    for level in expected_combinations:

        for folder in (Q2_DIR / level).iterdir():

            if not folder.is_dir():
                continue

            file = folder / "nested_stacking_oof.csv"

            if not file.exists():
                continue

            df = pd.read_csv(file)
            df = df.sort_values("PTID").reset_index(drop=True)

            if not df["PTID"].equals(reference["PTID"]):
                errors.append(f"{folder.name}: PTID différents.")

            if not df["target_real"].equals(reference["target_real"]):
                errors.append(f"{folder.name}: targets différents.")

            if not df["outer_fold"].equals(reference["outer_fold"]):
                errors.append(f"{folder.name}: folds externes différents.")

# ------------------------------------------------------------
# 4. Export et bilan
# ------------------------------------------------------------

audit_df = pd.DataFrame(audited)

audit_df.to_csv(
    Q2_DIR / "results" / "nested_stacking_audit.csv",
    index=False
)

print("\n" + "=" * 70)
print("BILAN DE L'AUDIT")
print("=" * 70)

print("Fichiers OOF audités :", len(audit_df))
print("Erreurs détectées :", len(errors))

if errors:
    print("\nERREURS :")
    for error in errors:
        print("-", error)
else:
    print("\nTOUS LES CONTROLES SONT VALIDES.")

print("\nRapport exporté :")
print(Q2_DIR / "results" / "nested_stacking_audit.csv")
