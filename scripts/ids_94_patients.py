import pandas as pd
try:
    from config import OUTPUT_DIR
except ImportError:
    from scripts.config import OUTPUT_DIR

sel = pd.read_csv(OUTPUT_DIR / "ADNI_T1_baseline_selected.csv")
coh = pd.read_csv(OUTPUT_DIR / "ADNI_MCI_AD_24M_cohort_with_PTID.csv")

cols = [c for c in ["PTID", "image_id", "target", "image_date", "days_from_baseline"] if c in sel.columns]
liste = sel[cols].merge(coh[["PTID", "RID"]].drop_duplicates("PTID"), on="PTID", how="left")
liste = liste[["RID"] + cols].sort_values("RID")

print(liste.to_string(index=False))
print("\nPatients :", liste["PTID"].nunique())
print(liste["target"].value_counts().sort_index())

liste.to_csv(OUTPUT_DIR / "ids_94_patients.csv", index=False)
print("\nFichier créé :", OUTPUT_DIR / "ids_94_patients.csv")