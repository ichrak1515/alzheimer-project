# Construction de la cohorte IRM – Projet Alzheimer ADNI

## 1. Objectif

Cette étape du projet consiste à construire une cohorte de patients atteints de Mild Cognitive Impairment (MCI), puis à identifier et sélectionner leurs acquisitions IRM cérébrales T1w à partir de la base de données ADNI.

L'objectif est de disposer d'une cohorte homogène permettant d'étudier la progression du MCI vers la maladie d'Alzheimer à l'aide de données d'imagerie cérébrale.

Deux classes sont étudiées :

- **sMCI (Stable MCI)** : patients dont le diagnostic MCI reste stable pendant la période de suivi définie.
- **pMCI (Progressive MCI)** : patients ayant évolué vers un diagnostic de maladie d'Alzheimer.

## 2. Exploration et préparation des données ADNI

Nous avons commencé par explorer les tables ADNI téléchargées afin de comprendre leur structure, les variables disponibles, les identifiants des participants et les informations relatives aux visites cliniques.

Les principales tables utilisées sont :

- DXSUM : historique des diagnostics et des visites.
- Key MRI : métadonnées des acquisitions IRM.
- DATADIC : dictionnaire des variables ADNI.

Les données ont été organisées localement dans le répertoire `data/raw/adni_tables/`.

## 3. Construction des labels de progression MCI

À partir des données DXSUM, nous avons identifié les participants présentant un diagnostic MCI à leur visite de baseline.

Nous avons ensuite analysé leur évolution diagnostique au cours du suivi afin de déterminer leur statut de progression.

Trois horizons temporels ont été étudiés :

- 24 mois ;
- 36 mois ;
- 48 mois.

Cette analyse a permis de distinguer les patients stables, les patients ayant progressé vers Alzheimer et les cas dont le suivi était insuffisant ou présentant des événements concurrents ou ambigus.

Les labels ont ensuite été construits et exportés dans des fichiers CSV pour les étapes suivantes.

## 4. Identification des participants

Après la construction des labels, nous avons extrait les identifiants RID des participants éligibles, puis établi la correspondance entre RID et PTID.

Cette étape a permis de disposer des identifiants nécessaires pour retrouver les participants dans les différentes tables ADNI et dans les métadonnées d'imagerie.

## 5. Identification et sélection des IRM T1w

Nous avons exploité la table ADNI Key MRI afin d'identifier les acquisitions de type T1w correspondant aux participants de la cohorte.

La sélection a été réalisée en plusieurs étapes :

1. Identification des participants MCI à la baseline.
2. Association des participants avec leurs métadonnées IRM à l'aide du PTID.
3. Analyse des dates des acquisitions par rapport à la date de baseline.
4. Identification des acquisitions T1w réalisées avant la baseline.
5. Étude des fenêtres temporelles de 90 et 180 jours.
6. Analyse des acquisitions multiples pour un même participant.
7. Inspection détaillée de certaines séries afin de comparer leurs caractéristiques techniques.

Les métadonnées examinées comprennent notamment la description de la série, le champ magnétique, le type d'acquisition, l'épaisseur des coupes, le constructeur et le modèle du scanner.

Une sélection automatique a ensuite été mise en place pour retenir une série par participant parmi les acquisitions disponibles dans les 90 jours précédant la baseline.

Les critères de classement prennent en compte :

- La proximité temporelle avec la baseline.
- La priorité aux acquisitions qui ne sont pas identifiées comme REPEAT.
- La priorité aux acquisitions à 3 Tesla.
- La priorité aux acquisitions 3D.

## 6. Constitution de la cohorte IRM de 306 participants

À l'issue de la sélection, une cohorte de 306 participants a été constituée.

Les identifiants des images sélectionnées ont été exportés afin de permettre leur téléchargement depuis ADNI.

Le téléchargement des acquisitions IRM a ensuite été réalisé en utilisant ces identifiants.

Les images téléchargées ont été organisées par participant, puis contrôlées afin de vérifier la disponibilité des fichiers et la correspondance avec les identifiants sélectionnés.

**Bilan du téléchargement et du contrôle :**

- 306 participants sélectionnés.
- 306 dossiers de participants vérifiés.
- 306 séries téléchargées, une par participant.
- 305 volumes IRM T1 exploitables après vérification.
- Un cas présentant uniquement une acquisition de type Localizer, non exploitable comme IRM T1 anatomique.

## 7. Prétraitement des volumes IRM

Les acquisitions DICOM exploitables ont été converties au format NIfTI.

Les volumes ont ensuite été préparés pour l'apprentissage profond à travers les opérations suivantes :

- Canonicalisation de l'orientation en RAS.
- Rééchantillonnage spatial à 2 mm.
- Normalisation des intensités.
- Recadrage ou padding autour du centre du cerveau.
- Uniformisation des dimensions à `(96, 112, 96)`.

Les volumes prétraités ont été sauvegardés afin de pouvoir être réutilisés directement lors de l'extraction des caractéristiques et de l'entraînement des modèles.

## 8. Résultat de cette étape

Cette étape a permis de construire une cohorte d'imagerie cérébrale structurée, associant les identifiants des participants, les labels de progression MCI et les acquisitions IRM correspondantes.

Les fichiers produits constituent la base de travail pour les prochaines étapes du projet :

- L'intégration des données cognitives.
- L'intégration des données génétiques et des biomarqueurs.
- La construction d'une table multimodale.
- L'entraînement et l'évaluation des modèles de classification.

## 9. Organisation des résultats

Les principales données générées sont organisées dans les répertoires suivants :

- `data/raw/adni_tables/` : tables ADNI originales.
- `data/processed/` : cohortes, listes d'identifiants, métadonnées et fichiers préparés.
- `data/processed/nifti_306/` : volumes IRM convertis au format NIfTI.
- `data/processed/mri_3d_cache/` : volumes IRM prétraités et mis en cache.

Les scripts de ce dossier retracent les différentes étapes de construction et de préparation de la cohorte IRM.