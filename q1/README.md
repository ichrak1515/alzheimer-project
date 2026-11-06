# RQ1 — Contribution de chaque modalité à la prédiction MCI → AD (24 mois)

Question : quel type de données (cognition, démographie, génétique,
biomarqueurs LCR, IRM) prédit le mieux la conversion MCI → Alzheimer ?
Chaque modalité est évaluée seule, avec les données disponibles à T0 uniquement.

## Population commune

Toutes les modalités sont évaluées sur **les mêmes 94 patients** MCI
(34 convertisseurs, 60 stables), définis par `outputs/ids_94_patients.csv`
(patients ayant une IRM T1 dans la fenêtre J-90 à J0).

La liste est lue via `SAMPLE_RIDS_FILE` dans `_shared/config.py`.

## Structure

```
q1/
├── _shared/                 # code commun à toutes les modalités
│   ├── config.py            # chemins, fenêtre T0, paramètres de validation
│   ├── cohort.py            # cohorte, sélection au baseline, sauvegarde
│   ├── evaluation.py        # modèles, validation croisée, métriques
│   └── summarize.py         # comparaison finale des modalités
├── 01_cognitive/            # MMSE, CDR, ADAS-Cog 13
├── 02_demographics/         # âge, sexe, éducation (PTDEMOG)
├── 03_genetique/            # génotype APOE (nombre d'allèles ε4 / ε2)
├── 04_biomarqueurs_lcr/     # Aβ42, tau, p-tau (Roche Elecsys)
├── 05_imagerie_irm/         # FreeSurfer (UCSFFSX7) : hippocampe, entorhinal
└── results/                 # sorties des modèles
```

Chaque dossier de modalité contient :
- `preprocessing.py` : extrait les variables au baseline et écrit `data/features.csv` ;
- `modeling.py` : entraîne les modèles et écrit `results/<modalité>_results.csv`.

## Ordre d'exécution

Depuis `q1/` (la cohorte `outputs/ADNI_MCI_AD_24M_cohort.csv` doit exister) :

```bash
for m in 01_cognitive 02_demographics 03_genetique 04_biomarqueurs_lcr 05_imagerie_irm; do
  (cd $m && python preprocessing.py && python modeling.py)
done
python _shared/summarize.py
```

Sous PowerShell, utiliser la boucle `foreach` sur une seule ligne.

Dépendances : `pandas numpy scikit-learn`.

## Règles appliquées

- **Pas de fuite temporelle** : chaque mesure est rattachée à T0 (date DXSUM `bl`)
  à +/- 60 jours (`BASELINE_WINDOW_DAYS`). Aucune visite de suivi n'est utilisée.
- **Pas de diagnostic dans les features** : le diagnostic définit la cible.
- **Population identique** : `evaluation.py` garde tous les patients de la
  population commune pour chaque modalité ; les valeurs manquantes ne sont pas
  supprimées.
- **Imputation et normalisation dans le pipeline** : elles sont apprises sur le
  fold d'entraînement uniquement.
- **Codes sentinelles ADNI** (-1, -4) convertis en valeurs manquantes.
- **Colonnes vides exclues** automatiquement, avec un avertissement.
- **Validation** : 5 folds × 5 répétitions, stratifiée sur la cible.
- **Modèles** : régression logistique (référence) et forêt aléatoire,
  avec pondération des classes (converters ≈ 36 %).

## Effectifs réels par modalité

Les 94 patients sont tous évalués, mais toutes les valeurs ne sont pas mesurées :

| Modalité | Patients avec mesure réelle | Reste |
|---|---|---|
| Cognition | 94 / 94 | — |
| Génétique | 94 / 94 | — |
| Démographie | 82 / 94 | 12 imputés |
| IRM (FreeSurfer) | 91 / 94 | 3 imputés |
| LCR | 45 / 94 | 49 imputés |

Les valeurs imputées (médiane apprise sur le fold d'entraînement) affaiblissent
les modalités concernées, en particulier le LCR. À préciser dans les conclusions.

## Limites connues

- **IRM** : 7 patients ont une mesure FreeSurfer prise de 8 à 29 jours après le
  T1 retenu (84 sur 91 sont le même jour). Les deux restent dans la fenêtre de
  ±60 jours autour de T0.
- **MoCA** : absent de la table fournie, non utilisé.
- **LCR** : Aβ40 vide dans cette extraction, donc le rapport Aβ42/Aβ40 est exclu.
- **Démographie** : AUROC inférieur à 0.5 (0.36 et 0.45). Avec ±0.08 et 94 patients,
  ce résultat est proche du hasard et ne doit pas être interprété.
- **Taille de l'échantillon** : 94 patients (34 convertisseurs). Les écarts-types
  sont larges ; une différence de quelques points d'AUROC n'est pas significative.
- **Noms de colonnes FreeSurfer** (ST29SV, ST88SV, ST24TA, ST83TA, ST10CV) repris
  du projet : à vérifier dans DATADIC avant usage.