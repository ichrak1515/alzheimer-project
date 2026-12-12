
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PATH = (
    PROJECT_ROOT
    / "outputs"
    / "medicalnet_3d_finetune_cv"
    / "oof_predictions.csv"
)


df = pd.read_csv(PATH)

prob = df["probability_pMCI"].to_numpy()
true = df["target"].to_numpy()

pred = (prob >= 0.5).astype(int)

print("========== AUDIT DES PRÉDICTIONS ==========")

print("\nDistribution des probabilités :")
print("Minimum :", prob.min())
print("Maximum :", prob.max())
print("Moyenne :", prob.mean())
print("Médiane :", np.median(prob))
print("Écart-type :", prob.std())

print("\nDistribution des prédictions :")
print("Prédit sMCI :", int((pred == 0).sum()))
print("Prédit pMCI :", int((pred == 1).sum()))

print("\nDistribution réelle :")
print("Réel sMCI :", int((true == 0).sum()))
print("Réel pMCI :", int((true == 1).sum()))

print("\nMatrice de confusion :")
print(pd.crosstab(
    pd.Series(true, name="Réel"),
    pd.Series(pred, name="Prédit"),
    dropna=False
))

print("\nProbabilités par classe réelle :")
print(
    df.assign(probability=prob)
    .groupby("target")["probability"]
    .describe()
)

print("\nAudit par fold :")

for fold, group in df.groupby("fold"):

    p = group["probability_pMCI"].to_numpy()
    y = group["target"].to_numpy()

    prediction = (p >= 0.5).astype(int)

    print(
        f"Fold {fold} | "
        f"min={p.min():.4f} | "
        f"max={p.max():.4f} | "
        f"moyenne={p.mean():.4f} | "
        f"prédit pMCI={(prediction == 1).sum()}"
    )
