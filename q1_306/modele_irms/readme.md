# Module IRM cérébrales — Classification sMCI / pMCI

## 1. Présentation

Ce dossier regroupe les scripts Python dédiés au traitement des images IRM cérébrales et à l'expérimentation de modèles de Deep Learning et de Machine Learning dans le cadre du projet de prédiction de la progression de la maladie d'Alzheimer à partir des données ADNI.

L'objectif de cette partie est de distinguer deux catégories de patients :

- **sMCI (Stable Mild Cognitive Impairment)** : patients dont le diagnostic MCI reste stable.
- **pMCI (Progressive Mild Cognitive Impairment)** : patients dont l'état évolue vers la maladie d'Alzheimer pendant la période de suivi définie.

La cohorte utilisée pour les expérimentations finales comprend **305 patients**.

## 2. Structure du dossier

```text
modele_irms/
│
├── 01_inventory_dicom.py
├── 02_inspect_suspect_dicoms.py
├── 03_verify_nifti.py
├── 04_visualize_nifti.py
├── 05_convert_cohort_306.py
├── 06_check_resnet_data.py
├── 07_train_resnet18_adni.py
├── 08_audit_predictions.py
├── 09_audit_mri_dates.py
├── 10_visualize_mri_slices.py
├── 11_extract_resnet18_features_cv.py
├── 12_test_medicalnet.py
├── 13_verify_medicalnet_weights.py
├── 14_preprocess_mri_3d.py
├── 15_extract_medicalnet_features.py
├── 16_evaluate_medicalnet_3d.py
├── 17_test_medicalnet_resnet18.py
├── 18_repeated_cv_medicalnet_3d.py
├── 19_finetune_medicalnet_3d.py
├── 20_audit_finetune_predictions.py
├── 21_train_mlp_medicalnet.py
├── 22_audit_mlp_predictions.py
├── 23_audit_medicalnet_frozen_v2.py
└── 24_audit_medicalnet_artifacts.py
```

## 3. Description des scripts

### 3.1. Préparation et vérification des données IRM

| Script | Rôle |
|---|---|
| `01_inventory_dicom.py` | Inventaire des fichiers DICOM de la cohorte. |
| `02_inspect_suspect_dicoms.py` | Inspection des séries DICOM suspectes. |
| `03_verify_nifti.py` | Vérification des fichiers NIfTI. |
| `04_visualize_nifti.py` | Visualisation des volumes IRM au format NIfTI. |
| `05_convert_cohort_306.py` | Conversion des examens de la cohorte au format NIfTI. |
| `09_audit_mri_dates.py` | Contrôle des dates associées aux examens IRM. |
| `10_visualize_mri_slices.py` | Visualisation des coupes IRM. |

### 3.2. Expérimentations ResNet18

| Script | Rôle |
|---|---|
| `06_check_resnet_data.py` | Vérification des données destinées à ResNet18. |
| `07_train_resnet18_adni.py` | Entraînement du modèle ResNet18 sur les données ADNI. |
| `08_audit_predictions.py` | Audit des prédictions obtenues. |
| `11_extract_resnet18_features_cv.py` | Extraction de caractéristiques ResNet18 dans le cadre de la validation croisée. |

### 3.3. Expérimentations MedicalNet3D

| Script | Rôle |
|---|---|
| `12_test_medicalnet.py` | Test initial de MedicalNet3D. |
| `13_verify_medicalnet_weights.py` | Vérification des poids pré-entraînés. |
| `14_preprocess_mri_3d.py` | Prétraitement des volumes IRM 3D. |
| `15_extract_medicalnet_features.py` | Extraction des caractéristiques avec MedicalNet3D. |
| `16_evaluate_medicalnet_3d.py` | Évaluation du modèle MedicalNet3D. |
| `17_test_medicalnet_resnet18.py` | Test de l'architecture MedicalNet ResNet18 3D. |
| `18_repeated_cv_medicalnet_3d.py` | Évaluation par validation croisée répétée. |
| `19_finetune_medicalnet_3d.py` | Expérimentation du fine-tuning de MedicalNet3D. |
| `20_audit_finetune_predictions.py` | Audit des prédictions du modèle fine-tuné. |

### 3.4. Expérimentations MLP et audits finaux

| Script | Rôle |
|---|---|
| `21_train_mlp_medicalnet.py` | Entraînement d'un MLP à partir des caractéristiques MedicalNet3D. |
| `22_audit_mlp_predictions.py` | Audit des prédictions du MLP. |
| `23_audit_medicalnet_frozen_v2.py` | Audit de l'expérience MedicalNet3D Frozen. |
| `24_audit_medicalnet_artifacts.py` | Vérification des caractéristiques, labels, métadonnées et prédictions OOF. |

## 4. Approche retenue : MedicalNet3D Frozen + Logistic Regression

Parmi les différentes approches expérimentées, le modèle retenu comme référence est **MedicalNet3D Frozen + Logistic Regression**.

### 4.1. Extraction des caractéristiques

L'architecture MedicalNet3D basée sur ResNet18 3D est utilisée comme extracteur de caractéristiques pré-entraîné.

Le réseau est conservé en mode Frozen : ses poids ne sont pas ajustés pendant l'entraînement du classifieur.

Chaque patient est représenté par un vecteur de **512 caractéristiques numériques**.

Les caractéristiques extraites sont ensuite utilisées pour entraîner un classifieur Logistic Regression.

### 4.2. Configuration du classifieur

| Paramètre | Valeur |
|---|---|
| Extracteur | MedicalNet3D ResNet18 |
| Mode | Frozen |
| Nombre de caractéristiques | 512 |
| Classifieur | Logistic Regression |
| Normalisation | StandardScaler |
| Régularisation C | 0.01 |
| Pondération des classes | balanced |
| Nombre de folds | 5 |
| Stratégie | StratifiedKFold |
| Seed | 42 |

### 4.3. Résultats obtenus

Les résultats de l'expérience de référence sont les suivants :

| Métrique | Résultat |
|---|---:|
| Nombre de patients | 305 |
| Nombre de caractéristiques | 512 |
| AUROC moyen CV | **0.6372** |
| Écart-type AUROC | 0.0142 |
| AUROC OOF | **0.6339** |
| Accuracy moyenne CV | 61.97 % |
| Accuracy OOF | 61.97 % |

L'AUROC moyen correspond à la moyenne des résultats obtenus sur les cinq folds. L'AUROC OOF est calculé à partir des prédictions hors fold regroupées pour les 305 patients.

Ces résultats montrent une capacité de discrimination modeste entre les deux classes. Le modèle est retenu comme meilleure approche parmi les expérimentations réalisées, sans constituer une validation clinique ou une preuve de généralisation sur une cohorte indépendante.

## 5. Audit des artefacts

Un audit dédié est réalisé avec :

`24_audit_medicalnet_artifacts.py`

Cet audit vérifie notamment :

- Les dimensions des matrices de caractéristiques, labels, métadonnées et prédictions.
- L'absence de valeurs NaN et Inf dans les caractéristiques.
- La présence et l'unicité des identifiants PTID.
- La cohérence des labels entre les différents fichiers.
- L'alignement des PTID entre les métadonnées et les prédictions OOF.
- La validité des probabilités et des prédictions binaires.

**Résultat de l'audit : 20 contrôles réussis sur 20.**

Le rapport est enregistré dans :

```text
outputs/
└── medicalnet_3d_frozen_v2/
    └── artifacts_audit_report.json
```

## 6. Suivi des expériences avec MLflow

MLflow est utilisé pour suivre et organiser les expérimentations.

Il permet notamment de conserver :

- Les paramètres des modèles.
- Les métriques de validation.
- Les prédictions.
- Les caractéristiques extraites.
- Les rapports et autres artefacts des expériences.

L'expérience de référence est enregistrée sous :

`ADNI_MedicalNet3D_Frozen_CV`

Le stockage MLflow utilise une base SQLite située à la racine du projet :

```text
Alzheimer_Projet/
└── mlflow.db
```

### Lancer l'interface MLflow

Depuis la racine du projet, avec l'environnement virtuel activé :

```powershell
mlflow ui --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Accéder ensuite à :

http://127.0.0.1:5000

## 7. Exécution des scripts

Les scripts sont numérotés pour faciliter leur identification et leur organisation.

Depuis la racine du projet :

```powershell
cd C:\Users\user\Desktop\Alzheimer_Projet
```

Activer l'environnement virtuel :

```powershell
.\.venv\Scripts\Activate.ps1
```

Exemple d'exécution d'un script :

```powershell
python q1_306/modele_irms/24_audit_medicalnet_artifacts.py
```

Les scripts d'expérimentation ne doivent pas nécessairement être exécutés tous à la suite : certains correspondent à des essais antérieurs ou à des évaluations alternatives.

Les chemins des données et des résultats doivent correspondre à l'organisation locale du projet.

## 8. Technologies utilisées

- **Python** : langage principal.
- **PyTorch** : traitement des volumes IRM et modèles de Deep Learning.
- **MedicalNet3D / ResNet18 3D** : extraction de caractéristiques.
- **Scikit-learn** : Logistic Regression, normalisation et validation croisée.
- **NumPy** : manipulation des caractéristiques numériques.
- **Pandas** : gestion des métadonnées et des résultats.
- **NiBabel / outils de conversion DICOM-NIfTI** : manipulation des volumes médicaux.
- **MLflow** : suivi et traçabilité des expériences.

## 9. Limites et perspectives

Les résultats obtenus constituent une première évaluation expérimentale sur une cohorte de 305 patients.

Plusieurs perspectives peuvent être envisagées :

- Évaluer le modèle sur une cohorte externe indépendante.
- Étudier l'influence des paramètres de prétraitement IRM.
- Comparer les caractéristiques MedicalNet3D à d'autres représentations.
- Explorer une approche multimodale combinant les IRM et les données cliniques.
- Étudier la calibration des probabilités et la robustesse des prédictions.
