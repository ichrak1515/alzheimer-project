# Modèle génétique – Prédiction de la conversion sMCI vers pMCI

## 1. Objectif

Cette modalité étudie l'apport des données génétiques APOE dans la prédiction de la conversion d'un patient présentant un Mild Cognitive Impairment (MCI) stable (sMCI) vers un MCI progressif (pMCI).

L'analyse repose principalement sur le génotype APOE, notamment la présence et le nombre d'allèles ε4.

## 2. Cohorte étudiée

La cohorte de référence contient 306 patients :

- 202 patients sMCI (`target = 0`).
- 104 patients pMCI (`target = 1`).

Le fichier génétique utilisé est :

`data/raw/adni_tables_11Dec2026/306-ID_Image_Cohort_APOERES_11Dec2026.csv`

L'audit confirme :
- 306 patients avec un PTID unique.
- Une correspondance complète avec la cohorte de référence.
- Aucun génotype manquant.
- Cinq génotypes observés : 2/3, 2/4, 3/3, 3/4 et 4/4.

Les champs administratifs et les informations de prélèvement ne sont pas utilisés comme variables prédictives.

## 3. Construction des variables

Trois représentations génétiques sont étudiées :

- `GENOTYPE` : génotype APOE original.
- `APOE4_DOSE` : nombre d'allèles ε4 (0, 1 ou 2).
- `APOE4_CARRIER` : indicateur de présence d'au moins un allèle ε4 (0 ou 1).

Le dataset final contient 306 patients et les colonnes suivantes :

`PTID`, `target`, `GENOTYPE`, `APOE4_DOSE`, `APOE4_CARRIER`.

Aucune donnée manquante n'est présente dans ce dataset.

## 4. Modélisation

Deux modèles sont comparés :

- Régression logistique (Logistic Regression).
- Random Forest.

La validation utilise une StratifiedKFold à 5 folds, avec mélange des données et `random_state=42`.

Les métriques évaluées sont :
- Accuracy
- Precision
- Recall (sensibilité)
- F1-score
- ROC-AUC

Les probabilités OOF (Out-of-Fold) sont également calculées afin de disposer d'une prédiction indépendante pour chaque patient.

## 5. Résultats

### Comparaison des représentations génétiques

| Représentation | Modèle | AUC CV moyenne | AUC OOF |
|---|---|---:|---:|
| APOE4_CARRIER | Logistic Regression | 0.6521 | 0.6194 |
| APOE4_CARRIER | Random Forest | 0.6521 | 0.6205 |
| APOE4_DOSE | Logistic Regression | 0.6661 | **0.6498** |
| APOE4_DOSE | Random Forest | 0.6661 | 0.6306 |
| GENOTYPE | Logistic Regression | 0.6808 | 0.6471 |
| GENOTYPE | Random Forest | **0.6850** | 0.6476 |

### Modèle retenu comme référence

La représentation `APOE4_DOSE` avec Logistic Regression est retenue comme référence provisoire pour la fusion multimodale.

Résultats OOF :

- ROC-AUC : 0.6498
- Accuracy : 0.6373
- Precision : 0.4771
- Sensibilité : 0.7019
- Spécificité : 0.6040
- F1-score : 0.5681

Matrice de confusion :

| | Prédit sMCI | Prédit pMCI |
|---|---:|---:|
| Réel sMCI | 122 | 80 |
| Réel pMCI | 31 | 73 |

Les performances indiquent un signal prédictif modéré. Les différences entre les représentations génétiques restent faibles ; le choix de `APOE4_DOSE` ne signifie donc pas qu'il est statistiquement supérieur aux autres représentations.

## 6. Export des prédictions OOF

Le fichier `genetic_oof_predictions.csv` contient une prédiction hors fold pour chacun des 306 patients.

Colonnes exportées :

- `PTID` : identifiant du patient.
- `target` : classe réelle.
- `fold` : fold de validation.
- `genetic_oof_probability` : probabilité prédite de pMCI.
- `genetic_oof_prediction` : classe prédite avec un seuil de 0.5.

Contrôles effectués :
- 306 lignes et 306 PTID uniques.
- Aucune valeur manquante.
- Probabilités comprises entre 0 et 1.
- Chaque patient possède une prédiction OOF.

AUC OOF après export : **0.6498**.

Ce fichier est destiné à être utilisé dans la future fusion multimodale. Les prédictions devront être associées aux autres modalités par `PTID`, et la cohérence des folds devra être vérifiée avant la fusion.

## 7. Organisation des fichiers

```text
modele_genetique/
│
├── README.md
│
├── 01_audit_genetic.py
├── 02_build_genetic_dataset.py
├── 03_train_genetic_models.py
├── 04_export_genetic_oof.py
│
└── results/
    ├── audit/
    ├── genetic_dataset_306.csv
    ├── genetic_cv_results.csv
    ├── genetic_oof_results.csv
    └── genetic_oof_predictions.csv
```

## 8. Exécution

Depuis la racine du projet :

```powershell
python q1_306\modele_genetique\01_audit_genetic.py
python q1_306\modele_genetique\02_build_genetic_dataset.py
python q1_306\modele_genetique\03_train_genetic_models.py
python q1_306\modele_genetique\04_export_genetic_oof.py
```

## 9. Conclusion

Les données APOE apportent une information prédictive utile, mais leur pouvoir discriminant reste limité lorsqu'elles sont utilisées seules.

Les probabilités OOF exportées permettront d'évaluer leur contribution à une approche multimodale combinant les informations génétiques, cognitives, démographiques, biologiques et IRM.

Les associations observées entre APOE4 et la progression du MCI sont descriptives et ne permettent pas de conclure à une relation causale.

## Glossaire des termes et colonnes génétiques – Français / العربية

| Terme / Colonne | Explication en français | الشرح بالعربية |
|---|---|---|
| **APOE** | Gène impliqué dans le transport des lipides. Il possède plusieurs variantes génétiques. | جين يساهم في نقل الدهون وتنظيم استقلابها في الجسم والدماغ. |
| **APOE ε2** | Variante du gène APOE généralement associée à un risque plus faible de maladie d'Alzheimer. | أحد أشكال جين APOE، ويرتبط عمومًا بانخفاض خطر الإصابة بمرض ألزهايمر. |
| **APOE ε3** | Variante la plus fréquente du gène APOE. | الشكل الأكثر انتشارًا من جين APOE. |
| **APOE ε4** | Variante génétique associée à une augmentation du risque de maladie d'Alzheimer. | شكل جيني يرتبط بارتفاع خطر الإصابة بمرض ألزهايمر. |
| **GENOTYPE** | Combinaison des deux variantes APOE héritées des parents, par exemple 3/4 ou 4/4. | التركيبة الجينية للأليلين الموروثين من الوالدين، مثل 3/4 أو 4/4. |
| **APOE4_CARRIER** | Indique si le patient possède au moins une copie de l'allèle ε4 : 0 = non, 1 = oui. | يحدد ما إذا كان المريض يحمل نسخة واحدة على الأقل من الأليل ε4: ‏0 = لا، ‏1 = نعم. |
| **APOE4_DOSE** | Nombre de copies de l'allèle ε4 : 0, 1 ou 2. | عدد نسخ الأليل ε4: صفر أو نسخة واحدة أو نسختان. |
| **PTID** | Identifiant unique du participant dans la base ADNI. | الرمز التعريفي الفريد للمشارك في قاعدة بيانات ADNI. |
| **RID** | Identifiant numérique du participant dans ADNI. | رقم تعريفي رقمي للمشارك في قاعدة بيانات ADNI. |
| **PHASE** | Phase de collecte des données ADNI à laquelle appartient l'enregistrement. | المرحلة البحثية من ADNI التي ينتمي إليها السجل. |
| **VISCODE** | Code indiquant la visite du participant lors de laquelle les données ont été collectées. | رمز يحدد زيارة المشارك التي جُمعت خلالها البيانات. |
| **APTESTDT** | Date associée au test ou à l'enregistrement APOE. | التاريخ المرتبط باختبار أو تسجيل بيانات APOE. |
| **APVOLUME** | Volume de l'échantillon biologique enregistré dans la base. | حجم العينة البيولوجية المسجل في قاعدة البيانات. |
| **APRECEIVE** | Information relative à la réception de l'échantillon. | معلومات متعلقة باستلام العينة. |
| **APAMBTEMP** | Température ambiante enregistrée pour l'échantillon. | درجة الحرارة المحيطة المسجلة للعينة. |
| **APRESAMP** | Information relative à l'échantillon reçu ou à son état. | معلومات متعلقة بالعينة المستلمة أو حالتها. |
| **APUSABLE** | Indique si l'échantillon est considéré comme utilisable. | يحدد ما إذا كانت العينة صالحة للاستخدام. |
| **SITEID** | Identifiant du centre de recherche ayant participé à la collecte. | رمز مركز البحث الذي شارك في جمع البيانات. |
| **USERDATE** | Date associée à l'enregistrement dans le système. | التاريخ المرتبط بتسجيل البيانات في النظام. |
| **USERDATE2** | Deuxième champ de date associé à l'enregistrement. | حقل تاريخ ثانٍ مرتبط بالسجل. |
| **update_stamp** | Horodatage technique de mise à jour de l'enregistrement. | طابع زمني تقني يحدد وقت تحديث السجل. |
| **ID** | Identifiant technique de l'enregistrement dans le fichier source. | معرّف تقني للسجل داخل الملف الأصلي. |

### Remarques sur les colonnes utilisées

- `APOE4_DOSE` est la variable d'entrée du modèle génétique de référence. Elle représente le nombre de copies de l'allèle APOE ε4 (0, 1 ou 2).
- `GENOTYPE` et `APOE4_CARRIER` ont également été évaluées comme variables d'entrée dans les expériences comparatives entre modèles.
- `PTID` sert uniquement à identifier les participants.
- `target` représente la variable cible à prédire : 0 = sMCI et 1 = pMCI.
- Les autres colonnes liées aux visites, aux échantillons et aux informations techniques servent à décrire ou contrôler les données, mais ne sont pas utilisées comme variables d'entrée des modèles.
### Interprétation des génotypes APOE

| Génotype | Nombre de copies ε4 | Interprétation |
|---|---:|---|
| 2/3 | 0 | Aucun allèle ε4 |
| 2/4 | 1 | Un allèle ε4 |
| 3/3 | 0 | Aucun allèle ε4 |
| 3/4 | 1 | Un allèle ε4 |
| 4/4 | 2 | Deux allèles ε4 |

**Remarque :** La présence de l'allèle ε4 est un facteur génétique associé au risque d'Alzheimer, mais elle ne constitue pas un diagnostic et ne permet pas de prédire avec certitude l'évolution d'un patient.

**ملاحظة:** وجود الأليل ε4 يرتبط بزيادة خطر الإصابة بمرض ألزهايمر، لكنه لا يمثل تشخيصًا طبيًا ولا يعني أن الإصابة بالمرض مؤكدة.