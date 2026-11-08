import pandas as pd
try:
    from config import OUTPUT_DIR, MANIFEST_FILE
except ImportError:
    from scripts.config import OUTPUT_DIR, MANIFEST_FILE

coh = pd.read_csv(OUTPUT_DIR / "ADNI_MCI_AD_24M_cohort_with_PTID.csv")
cand = pd.read_csv(OUTPUT_DIR / "ADNI_MRI_T1_candidates_near_baseline.csv")
sel = pd.read_csv(OUTPUT_DIR / "ADNI_T1_baseline_selected.csv")

print("Cohorte (MCI -> AD/stable à 24 mois) :", coh["RID"].nunique())
print("  dont PTID retrouvés               :", coh["PTID"].nunique())
print("Patients avec au moins une IRM T1   :", cand["PTID"].nunique())
print("Patients retenus (IRM J-90 à J0)    :", sel["PTID"].nunique())
print("\nRépartition finale des classes :")
print(sel["target"].value_counts().sort_index())

# Patients de la cohorte perdus, et à quelle étape
sans_irm = set(coh["PTID"].dropna()) - set(cand["PTID"])
hors_fenetre = set(cand["PTID"]) - set(sel["PTID"])
print("\nPerdus faute d'IRM T1 candidate      :", len(sans_irm))
print("Perdus par le filtre des 90 jours    :", len(hors_fenetre))