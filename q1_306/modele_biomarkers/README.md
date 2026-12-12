# Modalité biologique – Prédiction de la progression du MCI

## 1. Objectif

Cette modalité vise à étudier l'apport des biomarqueurs biologiques dans la prédiction de la progression des patients présentant un trouble cognitif léger (MCI).

L'objectif est de distinguer deux groupes :

- **sMCI (target = 0)** : patients dont le trouble cognitif léger reste stable.
- **pMCI (target = 1)** : patients dont le trouble cognitif léger évolue progressivement vers la maladie d'Alzheimer.

Les modèles utilisent trois biomarqueurs issus du liquide céphalorachidien (LCR).

## 2. Source des données

Les données proviennent de la base **ADNI (Alzheimer's Disease Neuroimaging Initiative)**.

Fichier biologique principal :

`306-ID_Image_Cohort_UPENNBIOMK_ROCHE_ELECSYS_11Dec2026.csv`

La cohorte de référence est :

`data/processed/cohort_final_306.csv`

### Audit de la couverture

- Nombre de patients dans la cohorte : 306.
- Nombre de patients présents dans le fichier biologique : 306.
- Patients manquants : 0.
- Patients supplémentaires : 0.

Les mesures biologiques ont été filtrées pour retenir uniquement les observations correspondant à la visite initiale (baseline).

## 3. Explication des colonnes utilisées

| Colonne | Explication en français | الشرح بالعربية |
|---|---|---|
| `PTID` | Identifiant unique du participant dans la base ADNI. | المعرّف الفريد للمشارك في قاعدة بيانات ADNI. |
| `target` | Classe à prédire : 0 = sMCI (MCI stable), 1 = pMCI (MCI progressif). | الفئة المراد التنبؤ بها: 0 = اعتلال إدراكي خفيف مستقر، 1 = اعتلال إدراكي خفيف تقدمي. |
| `ABETA42` | Concentration de la protéine bêta-amyloïde 42 dans le liquide céphalorachidien (LCR). | تركيز بروتين بيتا أميلويد 42 في السائل الدماغي الشوكي. |
| `TAU` | Concentration de la protéine Tau totale dans le liquide céphalorachidien. | تركيز بروتين تاو الكلي في السائل الدماغي الشوكي. |
| `PTAU` | Concentration de la protéine Tau phosphorylée dans le liquide céphalorachidien. | تركيز بروتين تاو المُفسفر في السائل الدماغي الشوكي. |

**Remarque :** `PTID` identifie le patient et `target` représente la variable cible. Les variables d'entrée des modèles sont `ABETA42`, `TAU` et `PTAU`.

## 4. Construction du dataset biologique

Le dataset final est construit à partir des mesures biologiques initiales et de la cohorte de référence de 306 patients.

### Variables retenues

- `ABETA42`
- `TAU`
- `PTAU`

### Variable exclue

`ABETA40` n'a pas été retenue dans le modèle principal car elle n'est disponible que pour 55 patients sur 306. Son utilisation aurait entraîné une perte importante de données.

Aucune imputation artificielle n'a été appliquée pour compléter les valeurs manquantes de cette variable.

### Dataset final

Fichier généré :

`results/biomarkers_dataset_306.csv`

Dimensions : **306 lignes × 5 colonnes**.

Répartition des classes :

| Classe | Nombre de patients |
|---|---:|
| sMCI (0) | 202 |
| pMCI (1) | 104 |
| Total | 306 |

Aucune valeur manquante ni aucun doublon de PTID n'ont été détectés dans le dataset final.

## 5. Statistiques descriptives des biomarqueurs

| Statistique | ABETA42 | TAU | PTAU |
|---|---:|---:|---:|
| Nombre de valeurs | 306 | 306 | 306 |
| Moyenne | 1088.90 | 288.91 | 27.94 |
| Écart-type | 631.56 | 127.64 | 14.81 |
| Minimum | 213.10 | 108.40 | 9.22 |
| Médiane | 880.30 | 252.95 | 23.45 |
| Maximum | 3672.00 | 816.90 | 96.93 |

### Comparaison descriptive entre les classes

| Biomarqueur | sMCI (moyenne) | pMCI (moyenne) |
|---|---:|---:|
| ABETA42 | 1278.54 | 720.56 |
| TAU | 252.44 | 359.74 |
| PTAU | 23.47 | 36.61 |

Dans cette cohorte, les patients pMCI présentent en moyenne des concentrations plus faibles d'ABETA42 et plus élevées de TAU et PTAU.

Ces différences sont des observations descriptives et ne démontrent pas à elles seules une relation causale.

## 6. Entraînement des modèles

Deux algorithmes de classification ont été comparés.

### 6.1 Logistic Regression

- Standardisation des variables avec `StandardScaler`.
- Paramètre `class_weight="balanced"`.
- Nombre maximal d'itérations : 2000.

### 6.2 Random Forest

- Nombre d'arbres : 300.
- `class_weight="balanced"`.
- `random_state=42`.
- Entraînement sans standardisation des variables.

### Protocole d'évaluation

Les deux modèles ont été évalués avec :

- StratifiedKFold.
- 5 folds.
- Mélange des données (`shuffle=True`).
- `random_state=42`.

Les métriques calculées sont :

- Accuracy.
- Precision.
- Sensitivity (Recall).
- Specificity.
- F1-score.
- ROC-AUC.

Les prédictions Out-of-Fold (OOF) sont obtenues en prédisant chaque patient uniquement avec un modèle entraîné sur les autres folds.

## 7. Résultats de validation croisée (CV)

| Modèle | ROC-AUC moyenne | Écart-type |
|---|---:|---:|
| Logistic Regression | **0.8339** | 0.0464 |
| Random Forest | 0.7953 | 0.0381 |

La Logistic Regression obtient la meilleure AUC moyenne sur les cinq folds.

## 8. Résultats Out-of-Fold (OOF)

| Métrique | Logistic Regression | Random Forest |
|---|---:|---:|
| ROC-AUC | **0.8263** | 0.7927 |
| Accuracy | **0.7614** | 0.7549 |
| Precision | 0.6099 | **0.6198** |
| Sensitivity | **0.8269** | 0.7212 |
| Specificity | 0.7277 | **0.7723** |
| F1-score | **0.7020** | 0.6667 |

### Matrices de confusion

**Logistic Regression**

| | Prédit sMCI | Prédit pMCI |
|---|---:|---:|
| Réel sMCI | 147 | 55 |
| Réel pMCI | 18 | 86 |

**Random Forest**

| | Prédit sMCI | Prédit pMCI |
|---|---:|---:|
| Réel sMCI | 156 | 46 |
| Réel pMCI | 29 | 75 |

## 9. Modèle biologique de référence

Le modèle retenu est :

**Logistic Regression avec ABETA42, TAU et PTAU.**

Résultats principaux :

- ROC-AUC OOF : **0.8263**.
- Accuracy : **76.14 %**.
- Sensibilité : **82.69 %**.
- Spécificité : **72.77 %**.
- F1-score : **0.7020**.

Ce modèle détecte 86 patients pMCI sur 104, avec 18 faux négatifs.

La Logistic Regression est retenue comme modèle de référence biologique, car elle présente la meilleure AUC OOF et la meilleure sensibilité parmi les deux modèles comparés.

## 10. Organisation des fichiers

```text
modele_biomarkers/
│
├── 01_audit_biomarkers.py
├── 02_build_biomarkers_dataset.py
├── 03_train_biomarkers_models.py
├── 04_audit_biomarkers_oof.py
│
├── README.md
│
└── results/
    ├── audit/
    │   └── biomarkers_baseline_audit.csv
    │
    ├── biomarkers_dataset_306.csv
    ├── biomarkers_cv_results.csv
    ├── biomarkers_oof_results.csv
    └── biomarkers_oof_predictions.csv
```

## 11. Limites et précautions

- Les résultats concernent une cohorte de 306 patients ADNI.
- Les évaluations sont internes et reposent sur une validation croisée à cinq folds.
- Aucune validation externe indépendante n'a été réalisée.
- Les résultats dépendent des variables biologiques retenues et du seuil de classification de 0.5 utilisé pour les prédictions binaires.
- Les différences observées entre sMCI et pMCI ne doivent pas être interprétées comme une preuve de causalité.
- Les performances des différentes modalités ne sont pas directement comparables sans tenir compte de leurs populations et partitions d'évaluation.

## 12. Conclusion

La modalité biologique présente un pouvoir discriminant intéressant pour distinguer les patients sMCI et pMCI.

Parmi les deux algorithmes évalués, la Logistic Regression obtient les meilleurs résultats globaux, avec une ROC-AUC OOF de 0.8263.

Les biomarqueurs ABETA42, TAU et PTAU constituent ainsi les variables biologiques retenues pour la suite du projet de fusion multimodale.
