# Q2 — Fusion multimodale ADNI avec Nested Stacking

## 1. Objectif du projet

L'objectif de cette deuxième partie (Q2) est d'étudier l'apport de la fusion multimodale pour prédire la conversion des patients atteints de Mild Cognitive Impairment (MCI) vers la maladie d'Alzheimer.

Nous cherchons notamment à répondre aux questions suivantes :

- La combinaison de plusieurs modalités améliore-t-elle les performances par rapport à une seule modalité ?
- Quelles modalités sont les plus complémentaires ?
- Quel est le meilleur groupe de modalités ?
- L'ajout de toutes les modalités apporte-t-il réellement un avantage ?

La tâche est une classification binaire :

- `0` : sMCI — Stable Mild Cognitive Impairment.
- `1` : pMCI — Progressive Mild Cognitive Impairment.

## 2. Cohorte utilisée

Nous avons constitué une cohorte commune aux cinq modalités.

| Élément | Valeur |
|---|---:|
| Patients communs | 305 |
| Patients sMCI (classe 0) | 201 |
| Patients pMCI (classe 1) | 104 |
| Nombre de modalités | 5 |
| Nombre de folds externes | 5 |
| Nombre total de combinaisons | 26 |

Le patient `130_S_2373` est absent de la cohorte MRI exploitable, car son examen DICOM correspondait à un localizer et non à une acquisition IRM exploitable pour notre pipeline.

Pour garantir la cohérence de la fusion, nous avons retenu les 305 patients présents dans les cinq modalités.

Les contrôles réalisés ont confirmé :

- 305 identifiants patients uniques.
- Aucune incohérence de target entre les modalités.
- Les mêmes patients et les mêmes folds externes pour toutes les combinaisons.

## 3. Les cinq modalités étudiées

### 3.1 MRI — Imagerie par résonance magnétique

Les caractéristiques MRI proviennent du modèle pré-entraîné MedicalNet3D Frozen.

- 305 patients.
- 512 caractéristiques par patient.
- Matrice finale : `(305, 512)`.
- Extraction de caractéristiques avec le modèle gelé.
- Classification avec Logistic Regression.

Le modèle MRI n'a pas été réentraîné pendant la fusion Q2.

### 3.2 Cognitive — Données cognitives

Variables utilisées :

| Variable | Description |
|---|---|
| `ADAS_TOTSCORE` | Score total ADAS-Cog |
| `ADAS_TOTAL13` | Score ADAS-Cog 13 |
| `CDR_CDGLOBAL` | Score global CDR |
| `CDR_CDRSB` | CDR Sum of Boxes |
| `MMSE_MMSCORE` | Score MMSE |

La variable MOCA a été auditée, mais exclue du modèle en raison de son taux important de valeurs manquantes.

### 3.3 Demographic — Données démographiques

Variables numériques :

- `AGE`
- `PTEDUCAT`

Variables catégorielles :

- `PTGENDER`
- `PTMARRY`
- `PTETHCAT`
- `PTRACCAT`
- `PTHAND`
- `PTHOME`

Les identifiants, dates de visite et variables administratives ne sont pas utilisés comme prédicteurs.

### 3.4 Genetic — Données génétiques

Variable retenue :

- `APOE4_DOSE`

Elle représente le nombre de copies de l'allèle APOE ε4.

Les autres représentations étudiées, notamment `GENOTYPE` et `APOE4_CARRIER`, n'ont pas été retenues pour le modèle génétique principal.

### 3.5 Biomarkers — Biomarqueurs biologiques

Variables utilisées :

- `ABETA42`
- `TAU`
- `PTAU`

La variable `ABETA40` a été exclue en raison de son taux important de valeurs manquantes.

## 4. Organisation des combinaisons

Nous avons testé toutes les combinaisons possibles de deux à cinq modalités.

| Niveau | Nombre de modalités | Nombre de combinaisons |
|---|---:|---:|
| A2 | 2 | 10 |
| A3 | 3 | 10 |
| A4 | 4 | 5 |
| A5 | 5 | 1 |
| **Total** | | **26** |

Les dossiers sont organisés comme suit :

```text
q2_306/
│
├── A2/
│   └── ... (10 combinaisons)
├── A3/
│   └── ... (10 combinaisons)
├── A4/
│   └── ... (5 combinaisons)
├── A5/
│   └── ... (1 combinaison)
│
├── results/
│   ├── nested_stacking_comparison.csv
│   ├── nested_stacking_audit.csv
│   ├── nested_stacking_fold_metrics.csv
│   └── nested_stacking_fold_summary.csv
│
├── 01_nested_stacking.py
├── 02_audit_nested_stacking.py
├── 03_analyse_folds.py
└── README.md
```

## 5. Méthodologie : Nested Stacking

Nous avons choisi une méthode de fusion appelée **Nested Stacking**.

Cette méthode utilise deux niveaux d'apprentissage :

- Un niveau de modèles de base (Base Models).
- Un niveau de fusion (Meta-Model).

### 5.1 Pourquoi avons-nous utilisé un Meta-Model ?

Nous avons utilisé un Meta-Model parce que chaque modalité apporte une information différente et complémentaire sur le patient.

Par exemple :

- MRI fournit des informations provenant de la structure cérébrale.
- Cognitive fournit des informations sur les capacités cognitives.
- Demographic apporte des informations sur le profil démographique.
- Genetic apporte des informations génétiques.
- Biomarkers fournit des informations biologiques.

Chaque modèle de base analyse sa propre modalité et produit une probabilité de conversion vers pMCI.

Cependant, nous ne voulons pas simplement juxtaposer les données des cinq modalités ou calculer la moyenne de leurs prédictions.

Nous voulons que le système apprenne comment combiner les prédictions des différents modèles et quelle importance leur accorder pour améliorer la décision finale.

C'est le rôle du Meta-Model.

**Son objectif est donc d'apprendre à exploiter les informations complémentaires des modèles de base afin de produire une prédiction finale.**

Par exemple, pour un patient, les modèles de base pourraient produire les probabilités suivantes (valeurs illustratives) :

| Modèle de base | Probabilité pMCI |
|---|---:|
| MRI | 0.70 |
| Cognitive | 0.90 |
| Genetic | 0.65 |
| Biomarkers | 0.85 |

Le Meta-Model reçoit ces probabilités comme variables d'entrée et apprend à les combiner pour produire une probabilité finale.

Il ne réalise pas une simple moyenne : il apprend les coefficients de combinaison à partir des données d'entraînement.

Cette approche permet notamment :

- De combiner les informations provenant de plusieurs modalités.
- D'apprendre les relations entre les prédictions des modèles de base et la classe réelle.
- D'exploiter les complémentarités entre les modalités.
- De comparer différentes combinaisons de modalités avec une même stratégie de fusion.

Nous avons choisi une Logistic Regression comme Meta-Model afin d'utiliser un modèle de fusion relativement simple et interprétable.

### 5.2 Modèles de base

Chaque modalité possède son propre modèle :

| Modalité | Modèle de base |
|---|---|
| MRI | StandardScaler + Logistic Regression |
| Cognitive | StandardScaler + Logistic Regression |
| Demographic | Imputation + StandardScaler + One-Hot Encoding + Logistic Regression |
| Genetic | StandardScaler + Logistic Regression |
| Biomarkers | StandardScaler + Logistic Regression |

Les modèles de base utilisent les paramètres définis dans les scripts Q1.

### 5.3 Validation croisée externe

Nous avons utilisé :

- StratifiedKFold
- 5 folds
- Shuffle = True
- Random state = 42

Chaque fold externe contient 61 patients en test et les autres patients sont utilisés pour l'entraînement.

La validation stratifiée conserve approximativement la proportion des deux classes dans chaque fold.

### 5.4 Validation croisée interne

Pour chaque fold externe :

1. Les données d'entraînement sont séparées en cinq folds internes.
2. Chaque modèle de base prédit les patients qu'il n'a pas vus pendant son entraînement.
3. Ces prédictions Out-of-Fold (OOF) constituent les entrées d'entraînement du Meta-Model.
4. Le Meta-Model apprend à combiner les probabilités des modalités.

Cette étape est importante pour éviter que le Meta-Model apprenne à partir de prédictions faites sur des patients déjà vus par les modèles de base.

### 5.5 Prédiction externe

Après la construction des prédictions internes :

1. Chaque modèle de base est réentraîné sur tout le train externe.
2. Il prédit les patients du test externe.
3. Le Meta-Model combine les probabilités obtenues.
4. Les prédictions externes sont enregistrées.

Ainsi, les patients du test externe ne servent ni à entraîner les modèles de base ni à entraîner le Meta-Model de leur fold.

### 5.6 Modèle de fusion

Le Meta-Model utilisé est une Logistic Regression avec :

- StandardScaler
- `class_weight="balanced"`
- `max_iter=2000`
- `random_state=42`

Chaque combinaison possède son propre Meta-Model.

## 6. Résultats globaux OOF

Les performances globales sont calculées à partir des 305 prédictions externes regroupées pour chaque combinaison.

Les meilleures combinaisons selon la ROC-AUC globale sont :

| Rang | Niveau | Combinaison | ROC-AUC globale | F1 |
|---:|---|---|---:|---:|
| 1 | A4 | MRI + Cognitive + Genetic + Biomarkers | 0.8946 | 0.7644 |
| 2 | A5 | Les cinq modalités | 0.8941 | 0.7644 |
| 3 | A3 | MRI + Cognitive + Biomarkers | 0.8925 | 0.7768 |
| 4 | A4 | MRI + Cognitive + Demographic + Biomarkers | 0.8924 | 0.7768 |
| 5 | A3 | Cognitive + Genetic + Biomarkers | 0.8919 | 0.7841 |
| 6 | A4 | Cognitive + Demographic + Genetic + Biomarkers | 0.8908 | 0.7632 |
| 7 | A3 | Cognitive + Demographic + Biomarkers | 0.8898 | 0.7773 |
| 8 | A2 | Cognitive + Biomarkers | 0.8894 | 0.7773 |

Ces résultats proviennent de `nested_stacking_comparison.csv`.

### Première interprétation

- La meilleure ROC-AUC globale est obtenue avec quatre modalités : MRI, Cognitive, Genetic et Biomarkers.
- L'utilisation des cinq modalités donne une performance très proche.
- La combinaison Cognitive + Biomarkers donne déjà de très bons résultats avec seulement deux modalités.
- La meilleure combinaison en F1 parmi ces résultats est Cognitive + Genetic + Biomarkers, avec un F1 de 0.7841.

## 7. Analyse des performances par fold

Après l'analyse globale, nous avons étudié la stabilité des performances sur les cinq folds externes.

Le script `03_analyse_folds.py` calcule pour chaque combinaison et chaque fold :

- ROC-AUC
- Accuracy
- Precision
- Sensitivity (Recall)
- Specificity
- F1-score
- Balanced Accuracy
- Matrice de confusion (TN, FP, FN, TP)

Nous calculons ensuite la moyenne et l'écart-type des métriques sur les cinq folds.

### 7.1 Top 8 selon la ROC-AUC moyenne

| Rang | Niveau | Combinaison | ROC-AUC moyenne | Écart-type |
|---:|---|---|---:|---:|
| 1 | A5 | Les cinq modalités | **0.9024** | 0.0467 |
| 2 | A4 | MRI + Cognitive + Genetic + Biomarkers | 0.9012 | 0.0451 |
| 3 | A4 | MRI + Cognitive + Demographic + Biomarkers | 0.9005 | 0.0476 |
| 4 | A3 | Cognitive + Genetic + Biomarkers | 0.9000 | 0.0457 |
| 5 | A3 | MRI + Cognitive + Biomarkers | 0.8996 | 0.0453 |
| 6 | A4 | Cognitive + Demographic + Genetic + Biomarkers | 0.8988 | 0.0429 |
| 7 | A3 | Cognitive + Demographic + Biomarkers | 0.8970 | 0.0446 |
| 8 | A2 | Cognitive + Biomarkers | 0.8957 | 0.0469 |

### 7.2 Comparaison des niveaux A2, A3, A4 et A5

Les résultats montrent que :

- A5 obtient la meilleure ROC-AUC moyenne : 0.9024.
- A4 obtient également des résultats très proches.
- Certaines combinaisons A3 et même A2 sont compétitives.
- Augmenter le nombre de modalités ne garantit pas systématiquement une amélioration.

La différence entre A5 et la meilleure combinaison A4 est seulement de 0.0012 en ROC-AUC moyenne.

### 7.3 Complémentarité des modalités

**Cognitive + Biomarkers**

Cette combinaison donne une ROC-AUC moyenne de 0.8957 avec seulement deux modalités.

Cela suggère une complémentarité intéressante entre les informations cognitives et biologiques.

**Apport de MRI**

L'intégration de MRI dans certaines combinaisons améliore légèrement les performances, mais son apport dépend des autres modalités présentes.

**Apport de Demographic**

La modalité démographique ne garantit pas une amélioration. Elle peut apporter une information complémentaire dans certaines combinaisons, mais son utilité doit être évaluée en fonction du groupe de modalités.

**Genetic**

La modalité génétique semble apporter une information complémentaire, notamment lorsqu'elle est associée aux données cognitives et aux biomarqueurs.

## 8. Différence entre les résultats globaux et les moyennes par fold

Il est important de distinguer deux calculs :

1. **ROC-AUC globale OOF** : calculée sur les 305 prédictions externes regroupées.
2. **ROC-AUC moyenne par fold** : calculée séparément sur chaque fold, puis moyennée sur les cinq folds.

Ces deux valeurs ne sont pas nécessairement identiques.

Par exemple :

| Combinaison | AUC globale OOF | AUC moyenne par fold |
|---|---:|---:|
| A5 — cinq modalités | 0.8941 | 0.9024 |
| A4 — MRI + Cognitive + Genetic + Biomarkers | 0.8946 | 0.9012 |
| A3 — Cognitive + Genetic + Biomarkers | 0.8919 | 0.9000 |
| A2 — Cognitive + Biomarkers | 0.8894 | 0.8957 |

Cette différence est normale : la ROC-AUC globale est calculée sur l'ensemble des patients, tandis que la moyenne par fold donne le même poids à chaque fold.

## 9. Contrôle qualité et audit

Nous avons créé le script `02_audit_nested_stacking.py` pour contrôler les fichiers de prédictions.

Les vérifications effectuées sont :

- Présence des 26 combinaisons.
- Présence de 305 patients dans chaque fichier.
- Absence de doublons de PTID.
- Absence de valeurs manquantes.
- Validité des identifiants de folds.
- Présence de 61 patients dans chaque fold externe.
- Probabilités comprises entre 0 et 1.
- Cohérence entre les probabilités, les prédictions et le seuil de classification de 0.5.
- Cohérence des patients, targets et folds entre les combinaisons.
- Recalcul de la ROC-AUC globale.

Résultat de l'audit :

- 26 fichiers OOF contrôlés.
- 0 erreur détectée.
- Tous les contrôles automatisés sont validés.

Attention : cet audit vérifie la cohérence technique des fichiers. Il ne constitue pas, à lui seul, une preuve de validité scientifique de la méthode.

## 10. Fichiers de résultats générés

| Fichier | Contenu |
|---|---|
| `nested_stacking_comparison.csv` | Comparaison globale des 26 combinaisons |
| `nested_stacking_audit.csv` | Résultats de l'audit technique |
| `nested_stacking_fold_metrics.csv` | Métriques détaillées pour chaque fold |
| `nested_stacking_fold_summary.csv` | Moyenne et écart-type sur les cinq folds |

Chaque dossier de combinaison contient également :

`nested_stacking_oof.csv`

Ce fichier contient les prédictions externes OOF avec :

- `PTID`
- `target_real`
- `outer_fold`
- `probability_pMCI`
- `prediction`

## 11. Conclusion provisoire

Les expériences montrent que la fusion multimodale peut donner de bonnes performances pour la prédiction de la conversion sMCI vers pMCI.

Les principaux enseignements sont :

1. La fusion des modalités cognitives et biologiques est particulièrement intéressante.
2. L'ajout de MRI et de Genetic permet d'obtenir des performances proches ou légèrement supérieures selon la combinaison.
3. L'ajout de toutes les modalités n'apporte pas une amélioration importante par rapport aux meilleures combinaisons à quatre modalités.
4. La modalité démographique ne semble pas indispensable dans les meilleures combinaisons.
5. Les performances doivent être interprétées en tenant compte de la variabilité entre les folds.

À ce stade, A5 possède la meilleure ROC-AUC moyenne par fold (0.9024), tandis que A4 MRI + Cognitive + Genetic + Biomarkers possède la meilleure ROC-AUC globale OOF (0.8946).

Il n'est donc pas encore possible de désigner une combinaison comme définitivement supérieure.

## 12. Limites et prochaines étapes

Les résultats actuels sont encourageants, mais plusieurs précautions sont nécessaires :

- La cohorte comporte seulement 305 patients.
- Les performances peuvent varier selon les folds.
- Les 26 combinaisons ont été évaluées sur les mêmes prédictions externes. Sélectionner la meilleure parmi ces combinaisons peut introduire un biais de sélection.
- Aucune validation externe indépendante n'a encore été réalisée.
- Les différences de ROC-AUC entre les meilleures combinaisons sont faibles.

### Prochaines étapes envisagées

1. Comparer les performances fold par fold des meilleures combinaisons A2, A3, A4 et A5.
2. Examiner les matrices de confusion et les métriques de chaque fold.
3. Étudier la stabilité des résultats et les intervalles de confiance.
4. Définir une stratégie de sélection du modèle final sans utiliser les mêmes données pour sélectionner et évaluer le modèle.
5. Préparer une comparaison claire entre les modèles unimodaux Q1 et les modèles multimodaux Q2.

---

**Statut actuel :** les 26 combinaisons Nested Stacking ont été entraînées, leurs prédictions OOF exportées, auditées et analysées globalement ainsi que par fold. La sélection définitive du modèle reste à effectuer.