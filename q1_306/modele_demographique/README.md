# Modèle démographique – Prédiction de la conversion sMCI vers pMCI

## 1. Objectif

Cette modalité étudie l'apport des caractéristiques démographiques des participants ADNI dans la prédiction de la progression du MCI.

L'objectif est d'évaluer si les informations liées à l'âge, au sexe, à l'éducation et à d'autres caractéristiques démographiques permettent de distinguer les patients sMCI et pMCI.

## 2. Source des données

La source principale est la table ADNI `PTDEMOG`.

Cette table contient 516 enregistrements et 306 participants uniques correspondant à la cohorte de référence.

La sélection des données initiales repose sur la visite Baseline (`VISCODE2 = sc`).

Lorsque plusieurs enregistrements existent pour un même participant, la règle de sélection définie lors de la préparation des données permet de conserver un seul enregistrement de référence.

Le dataset final contient 306 patients.

## 3. Glossaire des termes et colonnes – Français / العربية

| Colonne | Explication en français | الشرح بالعربية |
|---|---|---|
| **PTID** | Identifiant unique du participant ADNI. | الرمز التعريفي الفريد للمشارك في قاعدة بيانات ADNI. |
| **PHASE** | Phase du programme ADNI à laquelle appartient le participant ou l'enregistrement. | المرحلة البحثية من برنامج ADNI التي ينتمي إليها المشارك أو السجل. |
| **VISDATE** | Date de la visite du participant. | تاريخ زيارة المشارك. |
| **AGE** | Âge du participant au moment de l'évaluation initiale. | عمر المشارك عند إجراء التقييم الأولي. |
| **PTGENDER** | Sexe du participant enregistré dans la base. | جنس المشارك المسجل في قاعدة البيانات. |
| **PTEDUCAT** | Nombre d'années d'éducation du participant. | عدد سنوات التعليم التي تلقاها المشارك. |
| **PTMARRY** | Situation matrimoniale du participant. | الحالة الاجتماعية أو الزوجية للمشارك. |
| **PTETHCAT** | Catégorie ethnique enregistrée dans ADNI. | الفئة العرقية المسجلة في قاعدة بيانات ADNI. |
| **PTRACCAT** | Catégorie raciale enregistrée dans ADNI. | الفئة المتعلقة بالانتماء العرقي المسجلة في قاعدة البيانات. |
| **PTHAND** | Main dominante du participant. | اليد المهيمنة لدى المشارك، أي اليد التي يستعملها غالبًا. |
| **PTHOME** | Information relative à la situation ou au type de domicile du participant. | معلومات متعلقة بمحل إقامة المشارك أو نوع السكن. |
| **PTTLANG** | Langue principale ou langue maternelle déclarée par le participant. | اللغة الأساسية أو اللغة الأم التي صرّح بها المشارك. |
| **PTPLANG** | Langue préférée du participant, selon le champ enregistré dans ADNI. | اللغة المفضلة للمشارك حسب الحقل المسجل في ADNI. |
### Remarques sur les colonnes utilisées

- Les colonnes `AGE`, `PTEDUCAT`, `PTGENDER`, `PTMARRY`, `PTETHCAT`, `PTRACCAT`, `PTHAND` et `PTHOME` sont les variables d'entrée réellement utilisées pour entraîner les modèles démographiques.
- `PTID` sert uniquement à identifier les participants.
- `target` représente la variable cible à prédire : 0 = sMCI et 1 = pMCI.
- `PHASE` et `VISDATE` sont des informations de contexte utilisées lors de la préparation des données, et ne sont pas des variables d'entrée du modèle.
- `PTTLANG` et `PTPLANG` ne sont pas retenues comme variables d'entrée du modèle.

## 4. Préparation des données

Le fichier source contient 516 lignes et 306 participants uniques.

Les données de référence sont extraites à partir de la visite initiale.

Certaines duplications existent dans les enregistrements Baseline, notamment entre les phases ADNI1 et ADNIGO. La règle de sélection appliquée conserve l'enregistrement ADNI1 lorsqu'il existe un doublon correspondant.

Le dataset démographique final est :

`results/demographic_baseline_306.csv`

Il contient 306 lignes et 13 colonnes :

`PTID`, `PHASE`, `VISDATE`, `AGE`, `PTGENDER`, `PTEDUCAT`, `PTMARRY`, `PTETHCAT`, `PTRACCAT`, `PTHAND`, `PTHOME`, `PTTLANG`, `PTPLANG`.

L'audit a vérifié les identifiants, les valeurs manquantes, les doublons et les âges.

## 5. Statistiques descriptives de l'âge

| Statistique | Valeur |
|---|---:|
| Nombre de patients | 306 |
| Âge moyen | 71.498 ans |
| Écart-type | 7.336 ans |
| Âge minimum | 55.02 ans |
| Médiane | 71.75 ans |
| Âge maximum | 88.70 ans |

## 6. Modélisation

Deux modèles sont comparés :

- Logistic Regression.
- Random Forest.

La validation croisée utilise 5 folds stratifiés, avec `random_state=42`.

Les métriques étudiées sont Accuracy, Precision, Recall, F1-score et ROC-AUC.

## 7. Résultats

### Comparaison des modèles

| Modèle | AUC CV moyenne | Écart-type |
|---|---:|---:|
| Logistic Regression | 0.5797 | 0.0945 |
| Random Forest | 0.5548 | 0.0946 |

### Résultats OOF – Logistic Regression

| Métrique | Résultat |
|---|---:|
| Accuracy | 0.5523 |
| Precision | 0.3988 |
| Sensibilité (Recall) | 0.6250 |
| Spécificité | 0.5149 |
| F1-score | 0.4869 |
| ROC-AUC | 0.5674 |

Matrice de confusion :

| | Prédit sMCI | Prédit pMCI |
|---|---:|---:|
| Réel sMCI | 104 | 98 |
| Réel pMCI | 39 | 65 |

La régression logistique est conservée comme référence démographique provisoire.

## 8. Interprétation

Les caractéristiques démographiques seules présentent un pouvoir discriminant limité.

L'AUC OOF de 0.5674 est proche de 0.5, ce qui indique que cette modalité distingue difficilement les deux classes lorsqu'elle est utilisée seule.

Les données démographiques peuvent néanmoins apporter une information complémentaire dans la future fusion multimodale.

## 9. Conclusion

La modalité démographique ne constitue pas un modèle prédictif performant lorsqu'elle est utilisée seule dans cette expérience.

Elle reste cependant pertinente comme source complémentaire d'information pour la fusion avec les modalités cognitive, génétique, biologique et IRM.