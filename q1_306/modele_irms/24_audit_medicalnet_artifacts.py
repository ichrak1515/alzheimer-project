

from pathlib import Path
import json

import numpy as np
import pandas as pd


# ============================================================
# 1. CHEMINS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RUN_ID = "5d2ee13e585f477b9f2f14f74771a206"

RESULTS_DIR = (
    PROJECT_ROOT
    / "mlruns"
    / "3"
    / RUN_ID
    / "artifacts"
    / "results"
)

FEATURES_FILE = RESULTS_DIR / "features_medicalnet.npy"
LABELS_FILE = RESULTS_DIR / "labels.npy"
METADATA_FILE = RESULTS_DIR / "features_metadata.csv"
OOF_FILE = RESULTS_DIR / "oof_predictions.csv"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "medicalnet_3d_frozen_v2"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. CHARGEMENT
# ============================================================

print("\n" + "=" * 65)
print("AUDIT COMPLET - MEDICALNET3D FROZEN + LOGISTIC REGRESSION")
print("=" * 65)

for file in [
    FEATURES_FILE,
    LABELS_FILE,
    METADATA_FILE,
    OOF_FILE
]:
    if not file.exists():
        raise FileNotFoundError(f"Fichier introuvable : {file}")

features = np.load(FEATURES_FILE)
labels = np.load(LABELS_FILE)
metadata = pd.read_csv(METADATA_FILE)
oof = pd.read_csv(OOF_FILE)

labels = labels.reshape(-1)


# ============================================================
# 3. DIMENSIONS ET TYPES
# ============================================================

print("\n[1] DIMENSIONS")

print("Features :", features.shape)
print("Labels :", labels.shape)
print("Metadata :", metadata.shape)
print("OOF :", oof.shape)

print("\nType features :", features.dtype)
print("Type labels :", labels.dtype)


# ============================================================
# 4. VERIFICATION DES DIMENSIONS
# ============================================================

print("\n[2] COHERENCE DES DIMENSIONS")

checks = {}

checks["features_2d"] = features.ndim == 2
checks["features_305_patients"] = features.shape[0] == 305
checks["features_512_dimensions"] = features.shape[1] == 512
checks["labels_305"] = len(labels) == 305
checks["metadata_305"] = len(metadata) == 305
checks["oof_305"] = len(oof) == 305

for name, result in checks.items():
    print(f"{name:35s} : {'OK' if result else 'ECHEC'}")


# ============================================================
# 5. VERIFICATION NUMERIQUE DES FEATURES
# ============================================================

print("\n[3] QUALITE DES FEATURES")

features_nan = int(np.isnan(features).sum())
features_inf = int(np.isinf(features).sum())

print("NaN :", features_nan)
print("Inf :", features_inf)
print("Min :", float(np.nanmin(features)))
print("Max :", float(np.nanmax(features)))
print("Moyenne :", float(np.nanmean(features)))
print("Ecart-type :", float(np.nanstd(features)))

checks["features_no_nan"] = features_nan == 0
checks["features_no_inf"] = features_inf == 0


# ============================================================
# 6. VERIFICATION DES METADONNEES
# ============================================================

print("\n[4] METADONNEES")

required_metadata = {"PTID", "target", "label"}
required_oof = {
    "PTID",
    "target",
    "probability_pMCI",
    "prediction"
}

missing_metadata = required_metadata - set(metadata.columns)
missing_oof = required_oof - set(oof.columns)

if missing_metadata:
    raise ValueError(f"Colonnes metadata absentes : {missing_metadata}")

if missing_oof:
    raise ValueError(f"Colonnes OOF absentes : {missing_oof}")

print("Colonnes metadata :", metadata.columns.tolist())
print("Colonnes OOF :", oof.columns.tolist())

checks["metadata_no_missing"] = (
    metadata[["PTID", "target", "label"]].isna().sum().sum() == 0
)

checks["oof_no_missing"] = (
    oof[list(required_oof)].isna().sum().sum() == 0
)

checks["metadata_unique_ptid"] = metadata["PTID"].is_unique
checks["oof_unique_ptid"] = oof["PTID"].is_unique

print("PTID uniques metadata :", metadata["PTID"].nunique())
print("PTID uniques OOF :", oof["PTID"].nunique())

print("\nDistribution des classes :")
print(metadata["label"].value_counts())

print("\nDistribution target :")
print(metadata["target"].value_counts())


# ============================================================
# 7. ALIGNEMENT FEATURES / LABELS / METADATA
# ============================================================

print("\n[5] ALIGNEMENT DES DONNEES")

if len(features) == len(metadata):
    checks["features_metadata_rows"] = True
    print("Features et metadata : même nombre de lignes")
else:
    checks["features_metadata_rows"] = False
    print("ERREUR : nombre de lignes différent")

if len(labels) == len(metadata):
    checks["labels_metadata_rows"] = True
    print("Labels et metadata : même nombre de lignes")
else:
    checks["labels_metadata_rows"] = False

if len(labels) == len(metadata):
    labels_metadata_equal = np.array_equal(
        labels,
        metadata["target"].to_numpy()
    )

    checks["labels_match_metadata"] = labels_metadata_equal

    print(
        "Labels.npy == metadata.target :",
        labels_metadata_equal
    )

# Vérification des PTID et targets entre metadata et OOF

metadata_ptids = metadata["PTID"].astype(str).reset_index(drop=True)
oof_ptids = oof["PTID"].astype(str).reset_index(drop=True)

checks["same_ptid_set"] = (
    set(metadata_ptids) == set(oof_ptids)
)

checks["same_ptid_order"] = (
    metadata_ptids.equals(oof_ptids)
)

print("Même ensemble de PTID :", checks["same_ptid_set"])
print("Même ordre de PTID :", checks["same_ptid_order"])

if checks["same_ptid_set"]:
    oof_aligned = oof.set_index("PTID").loc[
        metadata["PTID"].astype(str)
    ]

    targets_equal = np.array_equal(
        metadata["target"].to_numpy(),
        oof_aligned["target"].to_numpy()
    )

    checks["metadata_oof_targets_match"] = targets_equal

    print("Targets metadata / OOF identiques :", targets_equal)


# ============================================================
# 8. VERIFICATION DES PROBABILITES
# ============================================================

print("\n[6] PROBABILITES OOF")

probabilities = oof["probability_pMCI"].to_numpy(dtype=float)
predictions = oof["prediction"].to_numpy()

checks["probabilities_in_range"] = bool(
    np.all((probabilities >= 0) & (probabilities <= 1))
)

checks["predictions_binary"] = bool(
    set(np.unique(predictions)).issubset({0, 1})
)

print("Probabilités entre 0 et 1 :", checks["probabilities_in_range"])
print("Prédictions binaires :", checks["predictions_binary"])

print("Probabilité minimale :", probabilities.min())
print("Probabilité maximale :", probabilities.max())


# ============================================================
# 9. RAPPORT FINAL
# ============================================================

print("\n" + "=" * 65)
print("RESULTAT FINAL DE L'AUDIT")
print("=" * 65)

for name, result in checks.items():
    print(f"{name:35s} : {'OK' if result else 'ECHEC'}")

total_checks = len(checks)
passed_checks = sum(checks.values())
failed_checks = total_checks - passed_checks

print("\nContrôles réussis :", passed_checks, "/", total_checks)
print("Contrôles échoués :", failed_checks)

if failed_checks == 0:
    print("\nTOUS LES CONTROLES SONT VALIDES.")
else:
    print("\nATTENTION : CERTAINS CONTROLES ONT ECHOUE.")


# ============================================================
# 10. SAUVEGARDE DU RAPPORT
# ============================================================

report = {
    "run_id": RUN_ID,
    "model": "MedicalNet3D Frozen + Logistic Regression",
    "patients": int(len(metadata)),
    "features_shape": list(features.shape),
    "labels_shape": list(labels.shape),
    "metadata_shape": list(metadata.shape),
    "oof_shape": list(oof.shape),
    "checks": {
        key: bool(value)
        for key, value in checks.items()
    },
    "total_checks": total_checks,
    "passed_checks": passed_checks,
    "failed_checks": failed_checks,
    "features_nan": features_nan,
    "features_inf": features_inf,
    "features_mean": float(np.mean(features)),
    "features_std": float(np.std(features)),
    "probability_min": float(probabilities.min()),
    "probability_max": float(probabilities.max()),
    "status": "PASS" if failed_checks == 0 else "WARNING"
}

report_path = OUTPUT_DIR / "artifacts_audit_report.json"

def convert_numpy_types(obj):
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, np.floating):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.bool_):
        return bool(obj)
    raise TypeError(f"Type non sérialisable : {type(obj)}")


with open(report_path, "w", encoding="utf-8") as f:
    json.dump(
        report,
        f,
        indent=4,
        ensure_ascii=False,
        default=convert_numpy_types
    )

print("\nRapport sauvegardé :")
print(report_path)

print("\n========== FIN AUDIT ==========\n")

print("\nRapport sauvegardé :")
print(report_path)

print("\n========== FIN AUDIT ==========\n")
