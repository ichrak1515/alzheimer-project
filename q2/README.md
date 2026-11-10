# Q2 — Fusion multimodale et étude d'ablation

## 1. Objectif

Cette partie du projet étudie l'apport de la fusion multimodale pour prédire la conversion de patients présentant un trouble cognitif léger (*Mild Cognitive Impairment — MCI*) vers la maladie d'Alzheimer dans un délai de 24 mois.

Les expériences combinent plusieurs modalités cognitives, démographiques, génétiques et biologiques. Une étude d'ablation complète l'analyse afin d'évaluer la contribution de chaque modalité aux performances prédictives.

## 2. Cohorte et données

Les expériences de fusion et l'étude d'ablation portent sur une cohorte de 94 patients :

- 34 patients convertisseurs vers Alzheimer ;
- 60 patients stables.

La variable cible distingue les patients convertisseurs des patients stables à l'horizon de 24 mois après le baseline.

### Modalités et variables

| Modalité | Variables | Nombre | Couverture |
|---|---|---:|---:|
| Cognition | MMSE, CDR-SB, CDR global, ADAS13 | 4 | 94/94 |
| Démographie | Âge, sexe (femme), niveau d'éducation | 3 | 82/94 |
| Génétique | Nombre d'allèles APOE ε4 et ε2 | 2 | 94/94 |
| Biomarqueurs du LCR | Aβ42, tau et p-tau transformés logarithmiquement | 3 | 45/94 |
| **Total** | | **12** | |

La couverture indique le nombre de patients disposant d'au moins une valeur pour la modalité. Les valeurs manquantes (notamment pour le LCR, disponible pour moins de la moitié des patients) sont imputées dans le pipeline de modélisation.

Les variables sont préparées dans les fichiers de caractéristiques de `q1/`. L'IRM n'est pas incluse dans les expériences présentées ici.

## 3. Méthodologie

Deux modèles de classification sont évalués :

- **Logistic Regression** : régression logistique avec imputation des valeurs manquantes et standardisation.
- **Random Forest** : ensemble d'arbres de décision avec imputation des valeurs manquantes.

Le prétraitement, les paramètres et la validation croisée sont définis dans les modules partagés du projet, notamment `q1/_shared/evaluation.py`.

### Métriques

- **AUROC** : capacité à distinguer les convertisseurs des patients stables.
- **AUPRC** : synthèse de la précision et du rappel.
- **Sensibilité** : proportion de convertisseurs correctement détectés.
- **Spécificité** : proportion de patients stables correctement identifiés.
- **F1-score** : compromis entre précision et rappel.

Les résultats sont présentés sous la forme **moyenne ± écart-type** sur les évaluations de validation croisée.

## 4. Expériences de fusion multimodale

Dix combinaisons de modalités sont évaluées.

| Expérience | Modalités | Variables |
|---|---|---:|
| Q2-01 | Cognition + démographie | 7 |
| Q2-02 | Cognition + génétique | 6 |
| Q2-03 | Cognition + LCR | 7 |
| Q2-04 | Démographie + génétique | 5 |
| Q2-05 | Démographie + LCR | 6 |
| Q2-06 | Cognition + démographie + génétique | 9 |
| Q2-07 | Cognition + démographie + LCR | 10 |
| Q2-08 | Cognition + génétique + LCR | 9 |
| Q2-09 | Démographie + génétique + LCR | 8 |
| Q2-10 | Cognition + démographie + génétique + LCR | 12 |

### 4.1 Comparaison des performances

#### AUROC

| Expérience | Logistic Regression | Random Forest |
|---|---:|---:|
| Q2-01 | 0,8340 ± 0,0850 | 0,8226 ± 0,1102 |
| Q2-02 | 0,8257 ± 0,0886 | **0,8502 ± 0,0902** |
| Q2-03 | 0,8269 ± 0,0765 | 0,8329 ± 0,1115 |
| Q2-04 | 0,5197 ± 0,0873 | 0,5625 ± 0,1044 |
| Q2-05 | 0,5327 ± 0,1137 | 0,5560 ± 0,1484 |
| Q2-06 | 0,8184 ± 0,0873 | 0,8390 ± 0,1059 |
| Q2-07 | 0,8235 ± 0,0810 | 0,8167 ± 0,1107 |
| Q2-08 | 0,8113 ± 0,0835 | 0,8429 ± 0,1044 |
| Q2-09 | 0,5642 ± 0,0875 | 0,6110 ± 0,1191 |
| Q2-10 | 0,8059 ± 0,0825 | 0,8232 ± 0,1082 |

#### AUPRC

| Expérience | Logistic Regression | Random Forest |
|---|---:|---:|
| Q2-01 | 0,7847 ± 0,1026 | 0,7683 ± 0,1322 |
| Q2-02 | 0,7666 ± 0,1042 | **0,7884 ± 0,1286** |
| Q2-03 | 0,7596 ± 0,0960 | 0,7698 ± 0,1423 |
| Q2-04 | 0,4259 ± 0,0717 | 0,4925 ± 0,1086 |
| Q2-05 | 0,4632 ± 0,1158 | 0,5234 ± 0,1209 |
| Q2-06 | 0,7464 ± 0,1147 | 0,7807 ± 0,1376 |
| Q2-07 | 0,7610 ± 0,1074 | 0,7623 ± 0,1381 |
| Q2-08 | 0,7407 ± 0,0978 | 0,7853 ± 0,1358 |
| Q2-09 | 0,4659 ± 0,0914 | 0,5662 ± 0,1233 |
| Q2-10 | 0,7285 ± 0,1122 | 0,7700 ± 0,1341 |

### 4.2 Interprétation

La combinaison **cognition + génétique (Q2-02)** obtient les meilleures performances moyennes observées parmi les dix expériences, avec Random Forest : une AUROC de 0,8502 et une AUPRC de 0,7884. Elle est suivie de près par Q2-08 (cognition + génétique + LCR, AUROC de 0,8429) et par Q2-01 avec la régression logistique (AUROC de 0,8340).

Les résultats montrent également que :

- Toutes les combinaisons contenant la cognition atteignent une AUROC comprise entre 0,81 et 0,85, quel que soit le modèle.
- Les trois combinaisons sans cognition (Q2-04, Q2-05, Q2-09) sont proches du niveau du hasard, avec des AUROC comprises entre 0,52 et 0,61.
- Les écarts entre les combinaisons contenant la cognition sont faibles au regard des écarts-types (environ 0,08 à 0,11).
- La fusion des quatre modalités (Q2-10, AUROC de 0,8059 et 0,8232) n'améliore pas les performances par rapport aux combinaisons utilisant moins de modalités.
- L'ajout du LCR n'apporte pas de gain visible : Q2-03 (cognition + LCR) reste proche de Q2-02 et de Q2-01, et Q2-09 (sans cognition) reste faible malgré le LCR.

Ces observations sont descriptives et ne démontrent pas, à elles seules, la supériorité statistique d'une combinaison.

## 5. Étude d'ablation — Q2-11

### 5.1 Objectif

L'étude d'ablation part de la configuration complète Q2-10 et supprime une modalité à la fois. Les cinq configurations sont évaluées sur les mêmes 94 patients.

| Configuration | Modalités conservées | Variables |
|---|---|---:|
| Complet | Cognition + démographie + génétique + LCR | 12 |
| Sans cognition | Démographie + génétique + LCR | 8 |
| Sans démographie | Cognition + génétique + LCR | 9 |
| Sans génétique | Cognition + démographie + LCR | 10 |
| Sans LCR | Cognition + démographie + génétique | 9 |

### 5.2 Résultats de l'ablation

#### AUROC

| Configuration | Logistic Regression | Random Forest |
|---|---:|---:|
| Complet | 0,8059 ± 0,0825 | 0,8232 ± 0,1082 |
| Sans cognition | 0,5642 ± 0,0875 | 0,6110 ± 0,1191 |
| Sans démographie | 0,8113 ± 0,0835 | **0,8429 ± 0,1044** |
| Sans génétique | 0,8235 ± 0,0810 | 0,8167 ± 0,1107 |
| Sans LCR | 0,8184 ± 0,0873 | 0,8390 ± 0,1059 |

#### AUPRC

| Configuration | Logistic Regression | Random Forest |
|---|---:|---:|
| Complet | 0,7285 ± 0,1122 | 0,7700 ± 0,1341 |
| Sans cognition | 0,4659 ± 0,0914 | 0,5662 ± 0,1233 |
| Sans démographie | 0,7407 ± 0,0978 | **0,7853 ± 0,1358** |
| Sans génétique | 0,7610 ± 0,1074 | 0,7623 ± 0,1381 |
| Sans LCR | 0,7464 ± 0,1147 | 0,7807 ± 0,1376 |

### 5.3 Interprétation de l'ablation

- **Cognition :** sa suppression entraîne une chute importante de l'AUROC, de 0,8232 à 0,6110 pour Random Forest et de 0,8059 à 0,5642 pour la régression logistique. C'est la seule modalité dont le retrait dégrade nettement les performances.
- **LCR :** sa suppression ne dégrade pas les performances : l'AUROC de Random Forest passe de 0,8232 à 0,8390. Dans cette cohorte, le LCR n'apporte donc pas de gain prédictif apparent, ce qui est à relier à sa couverture partielle (45 patients sur 94).
- **Génétique :** sa suppression entraîne une variation faible de l'AUROC de Random Forest (0,8232 à 0,8167) et une légère hausse pour la régression logistique (0,8059 à 0,8235).
- **Démographie :** sa suppression augmente l'AUROC de Random Forest à 0,8429. Dans cette cohorte, les variables démographiques n'apportent pas d'amélioration apparente à la configuration complète.

La meilleure AUROC observée pour Random Forest est de 0,8502 avec cognition + génétique dans Q2-02, et de 0,8429 sans démographie dans l'ablation Q2-11.

Les différences restent exploratoires compte tenu de la taille de la cohorte et de la variabilité des évaluations.

## 6. Résultats complémentaires de Q2-10

Pour la configuration complète, les autres métriques sont :

| Modèle | Sensibilité | Spécificité | F1-score |
|---|---:|---:|---:|
| Logistic Regression | 0,7438 ± 0,1601 | 0,7567 ± 0,1380 | 0,6813 ± 0,0867 |
| Random Forest | 0,7086 ± 0,1690 | 0,7867 ± 0,1275 | 0,6771 ± 0,1174 |

La régression logistique présente ici une sensibilité moyenne plus élevée, tandis que Random Forest présente une spécificité plus élevée. Les F1-scores sont très proches.

## 7. Structure du dossier

```text
q2/
├── README.md
├── 01_cognitive_demographics/
├── 02_cognitive_genetique/
├── 03_cognitive_lcr/
├── 04_demographics_genetique/
├── 05_démographie_LCR/
├── 06_cognitive_demographics_genetique/
├── 07_cognitive_demographics_lcr/
├── 08_cognitive_genetique_lcr/
├── 09_demographics_genetique_lcr/
├── 10_cognitive_demographics_genetique_lcr/
└── 11_ablation/
```

Chaque dossier d'expérience contient son script `modeling.py` et un dossier `results/` avec les résultats correspondants.

Le dossier `11_ablation/` contient notamment :

- `modeling.py` : exécution des cinq configurations ;
- `results/cohorte_ablation_rids.csv` : identifiants des patients retenus ;
- `results/ablation_details.csv` : résultats détaillés des expériences ;
- `results/ablation_summary.csv` : résumé des performances.

## 8. Conclusion générale

Les expériences montrent que les variables cognitives portent l'essentiel du signal prédictif dans cette cohorte : toutes les combinaisons qui les contiennent atteignent une AUROC d'environ 0,81 à 0,85, alors que les combinaisons sans cognition restent proches du hasard. Random Forest atteint sa meilleure AUROC moyenne (0,8502) et sa meilleure AUPRC moyenne (0,7884) avec cognition + génétique.

L'étude d'ablation confirme l'importance de la cognition. En revanche, les biomarqueurs du LCR, la génétique et la démographie n'apportent pas de gain net une fois la cognition présente, et l'ajout de toutes les modalités ne garantit pas une amélioration des résultats.

La cohorte étant limitée à 94 patients, avec une couverture partielle de la démographie (82/94) et surtout du LCR (45/94), ces résultats doivent être considérés comme préliminaires. Une validation indépendante, une analyse plus approfondie des valeurs manquantes et une évaluation de la robustesse des modèles sont nécessaires avant d'envisager une utilisation clinique.