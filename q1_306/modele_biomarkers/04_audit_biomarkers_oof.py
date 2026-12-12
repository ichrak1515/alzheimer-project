
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"

print("=" * 65)
print("AUDIT DES PREDICTIONS OOF BIOLOGIQUES")
print("=" * 65)

pred = pd.read_csv(RESULTS / "biomarkers_oof_predictions.csv")

print("\nDimensions :", pred.shape)
print("\nModèles :")
print(pred["model"].value_counts())

for model_name, group in pred.groupby("model"):

    print(f"\n--- {model_name} ---")

    print("Patients :", len(group))
    print("PTID uniques :", group["PTID"].nunique())
    print("Doublons :", group["PTID"].duplicated().sum())

    print("\nValeurs manquantes :")
    print(group.isna().sum())

    print("\nRépartition des folds :")
    print(group["fold"].value_counts().sort_index())

    print("\nAUC OOF :", round(
        __import__("sklearn.metrics").metrics.roc_auc_score(
            group["target"],
            group["biomarker_oof_probability"]
        ), 4
    ))

    assert len(group) == 306
    assert group["PTID"].nunique() == 306
    assert group["PTID"].duplicated().sum() == 0
    assert group.isna().sum().sum() == 0

print("\n" + "=" * 65)
print("AUDIT TERMINE")
print("=" * 65)
