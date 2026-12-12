# Modèle cognitif – Prédiction de la conversion sMCI vers pMCI

## 1. Objectif

Cette modalité étudie l'utilisation des scores des tests cognitifs pour prédire l'évolution des patients présentant un trouble cognitif léger (MCI).

L'objectif est de distinguer :
- sMCI : patients dont l'état reste stable.
- pMCI : patients dont l'état évolue progressivement.

## 2. Sources des données

Les données proviennent des tables ADNI suivantes :

- ADAS
- CDR
- MMSE
- MOCA
- DXSUM

La cohorte de référence contient 306 patients :
- 202 sMCI (`target = 0`).
- 104 pMCI (`target = 1`).

Le fichier de référence est `cohort_final_306.csv`.

## 3. Glossaire des termes et colonnes – Français / العربية

| Terme / colonne | Explication en français | الشرح بالعربية |
|---|---|---|
| **ADAS** | Alzheimer's Disease Assessment Scale : échelle utilisée pour évaluer les troubles cognitifs liés à Alzheimer. | مقياس لتقييم الاضطرابات المعرفية المرتبطة بمرض ألزهايمر. |
| **ADAS_TOTSCORE** | Score total de l'évaluation ADAS. | النتيجة الإجمالية لاختبار ADAS. |
| **ADAS_TOTAL13** | Score calculé à partir de 13 éléments de l'évaluation ADAS. | النتيجة المحسوبة انطلاقًا من 13 عنصرًا في اختبار ADAS. |
| **CDR** | Clinical Dementia Rating : échelle qui évalue la sévérité des troubles cognitifs et fonctionnels. | مقياس لتقييم شدة الاضطرابات المعرفية والوظيفية. |
| **CDR_CDGLOBAL** | Score global de l'échelle CDR. | النتيجة الإجمالية لمقياس CDR. |
| **CDR_CDRSB** | CDR Sum of Boxes : somme des scores de plusieurs domaines évalués par le CDR. | مجموع درجات المجالات المختلفة التي يقيسها اختبار CDR. |
| **MMSE** | Mini-Mental State Examination : test court évaluant plusieurs fonctions cognitives. | اختبار مختصر لتقييم عدة وظائف معرفية مثل الذاكرة والانتباه والتوجه. |
| **MMSE_MMSCORE** | Score obtenu au test MMSE. | النتيجة التي يحصل عليها المشارك في اختبار MMSE. |
| **MOCA** | Montreal Cognitive Assessment : test de dépistage des troubles cognitifs. | اختبار مونتريال للتقييم المعرفي، يُستخدم للكشف عن الاضطرابات المعرفية. |
| **PTID** | Identifiant unique du participant ADNI. | الرمز التعريفي الفريد للمشارك في قاعدة بيانات ADNI. |
| **target** | Classe à prédire : 0 pour sMCI et 1 pour pMCI. | الفئة المطلوب التنبؤ بها: 0 للحالة المستقرة و1 للحالة المتطورة. |
| **VISCODE** | Code de la visite pendant laquelle le test a été effectué. | رمز الزيارة التي أُجري خلالها الاختبار. |
| **Baseline** | Évaluation initiale du patient servant de référence pour l'étude. | التقييم الأولي للمريض الذي يُستخدم كمرجع في الدراسة. |
### Remarques sur les colonnes utilisées

- Les colonnes `ADAS_TOTSCORE`, `ADAS_TOTAL13`, `CDR_CDGLOBAL`, `CDR_CDRSB` et `MMSE_MMSCORE` sont les variables d'entrée réellement utilisées pour entraîner les modèles cognitifs.
- `PTID` sert uniquement à identifier les participants.
- `target` représente la variable cible à prédire.
- `MOCA` a été étudié lors de l'audit des données, mais n'a pas été retenu dans le modèle principal en raison du nombre important de valeurs manquantes.
- `VISCODE` et `Baseline` sont utilisés pour identifier et sélectionner les évaluations initiales des patients. Ils ne sont pas des variables d'entrée du modèle.

## 4. Préparation des données

Les scores cognitifs sont extraits des évaluations initiales (Baseline).

Les variables retenues sont :

- `ADAS_TOTSCORE`
- `ADAS_TOTAL13`
- `CDR_CDGLOBAL`
- `CDR_CDRSB`
- `MMSE_MMSCORE`

Le score MOCA n'a pas été retenu dans cette première modélisation, car il est trop incomplet dans la cohorte : seulement 44 scores disponibles et 262 valeurs manquantes.

Les patients ne sont pas supprimés de la cohorte pour cette raison.

Le dataset cognitif final conserve les 306 patients.

## 5. Modélisation

Les modèles comparés sont :

- Logistic Regression.
- Random Forest.

La validation utilise une StratifiedKFold à 5 folds, avec `shuffle=True` et `random_state=42`.

Les métriques évaluées sont Accuracy, Precision, Recall, F1-score et ROC-AUC.

Les prédictions Out-of-Fold (OOF) permettent d'obtenir une prédiction pour chaque patient sans entraîner le modèle sur ses propres données.

## 6. Résultats

### Comparaison des modèles

| Modèle | AUC CV moyenne | Écart-type |
|---|---:|---:|
| Logistic Regression | 0.8473 | 0.0362 |
| Random Forest | 0.8223 | 0.0324 |

### Résultats OOF – Logistic Regression

| Métrique | Résultat |
|---|---:|
| Accuracy | 0.7647 |
| Precision | 0.6290 |
| Sensibilité (Recall) | 0.7500 |
| Spécificité | 0.7723 |
| F1-score | 0.6842 |
| ROC-AUC | 0.8478 |

Matrice de confusion :

| | Prédit sMCI | Prédit pMCI |
|---|---:|---:|
| Réel sMCI | 156 | 46 |
| Réel pMCI | 26 | 78 |

La régression logistique est retenue comme modèle cognitif de référence, avec une AUC OOF de 0.8478.

## 7. Interprétation

Les variables cognitives présentent le meilleur pouvoir discriminant parmi les modalités évaluées jusqu'à présent.

Les résultats indiquent que les scores des tests cognitifs apportent une information importante pour distinguer les patients sMCI et pMCI.

Ces performances doivent toutefois être interprétées dans le cadre de la cohorte et de la définition des classes utilisées.

## 8. Conclusion

La modalité cognitive constitue une source d'information importante pour la future fusion multimodale.

La régression logistique est retenue comme modèle de référence avec une AUC OOF de 0.8478.