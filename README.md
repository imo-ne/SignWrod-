# SignWord — détection de signes d'urgence en langue des signes américaine (ASL)

Projet de fin d'année (PFA) de **Imane** et **Saad Halal**.

> ⚠️ **Démonstration académique.** Aucune alerte réelle n'est envoyée. Ce projet ne remplace en aucun cas un
> moyen d'appel d'urgence fiable (en France : **112**, et **114** par SMS/fax pour les personnes sourdes ou
> malentendantes).

**Ce document est un guide de reprise** : il explique ce qui a été fait, pourquoi, comment tout faire tourner sur
un autre ordinateur, comment vérifier qu'on obtient les mêmes résultats, et par où continuer.

## Sommaire

1. [En 30 secondes](#1-en-30-secondes)
1bis. [**Reprendre directement, sans rien réentraîner**](#1bis-reprendre-directement-sans-rien-réentraîner)
2. [Contexte et historique du projet](#2-contexte-et-historique-du-projet)
3. [Lexique](#3-lexique)
4. [Vue d'ensemble du pipeline](#4-vue-densemble-du-pipeline)
5. [Installation](#5-installation)
6. [Obtenir les données](#6-obtenir-les-données)
7. [Reproduire le travail, phase par phase](#7-reproduire-le-travail-phase-par-phase)
8. [À quoi sert chaque script](#8-à-quoi-sert-chaque-script)
9. [Organisation des dossiers et formats de fichiers](#9-organisation-des-dossiers-et-formats-de-fichiers)
10. [Résultats détaillés](#10-résultats-détaillés)
11. [Règles à respecter pour continuer](#11-règles-à-respecter-pour-continuer)
12. [Problèmes fréquents](#12-problèmes-fréquents)
13. [Pour continuer : ce qu'il reste à faire](#13-pour-continuer--ce-quil-reste-à-faire)
14. [Limites connues](#14-limites-connues)
15. [Données, licences, auteurs](#15-données-licences-auteurs)

---

## 1. En 30 secondes

- **But** : repérer dans un flux vidéo 7 signes ASL d'urgence — `HELP`, `FIRE`, `DANGER`, `ACCIDENT`, `BLEED`,
  `SICK`, `PAIN` — parmi tous les autres mots (classe `other`), puis déclencher une alerte **seulement après
  confirmation de l'utilisateur** (alerte simulée).
- **Méthode** : une IA pré-entraînée (MediaPipe) extrait les points du corps et des mains de la vidéo ; un réseau
  de neurones léger (GRU) lit ces points sur une fenêtre de 1,6 s ; on moyenne 3 réseaux ; un seuil et une
  persistance évitent les alertes isolées.
- **Où on en est** : la partie *détection* est faite et évaluée honnêtement (signeurs jamais vus). L'interface
  webcam avec confirmation et alerte simulée **n'est pas réalisée**. Le jeu de **test reste fermé** (à ouvrir une
  seule fois, à la fin).
- **Résultat principal** : sur des signeurs jamais vus, ≈ **80 %** des signes d'urgence sont reconnus avec
  ≈ **0,3 %** de fausses alarmes par vidéo ; en flux continu simulé, **78 %** détectés pour **≈ 5 fausses alarmes
  par heure**, délai médian **0,9 s**.

## 1bis. Reprendre directement, sans rien réentraîner

Les **modèles entraînés** et les **résultats** sont fournis : on peut continuer le travail (application,
évaluation finale…) sans refaire les téléchargements ni les entraînements.

**Dans le dépôt Git** (rien à faire) : `models/*.pt` (3 modèles finaux + 5 modèles « sans le fold k »),
`data/clean/` (tableau des vidéos, classes, folds par signeur, probabilités d'évaluation, flux simulés),
`data/subset.csv`, `data/vocab.txt`.

**Hors dépôt, dans une archive** (trop lourde pour Git) : `signword_data.zip`, qui contient
`data/clean/dataset_L48.npz` (fenêtres normalisées) et `data/keypoints/` (points clés de toutes les vidéos).
Lien de téléchargement : **LIEN_A_AJOUTER**.

```bash
git clone https://github.com/imo-ne/SignWrod-.git && cd SignWrod-
# installer l'environnement : voir la section 5
# télécharger signword_data.zip, le placer à la racine du projet, puis :
tar -xf signword_data.zip                     # recrée data/clean/dataset_L48.npz et data/keypoints/
python scripts/00_check_setup.py              # doit finir par « Tout est prêt »
```

Les vidéos (1,9 Go) ne sont **pas** nécessaires pour continuer. Ensuite, aller directement à la
[section 13](#13-pour-continuer--ce-quil-reste-à-faire) et lire la section 11 (règles à respecter).

## 2. Contexte et historique du projet

1. **Idée de départ** : reconnaître des mots isolés en ASL et prédire le mot suivant (ASL Citizen pour les
   vidéos, How2Sign pour les textes). Cette partie a donné les notebooks d'exploration et de nettoyage (06 à 08).
   Il a été conclu qu'un traducteur complet de langue des signes n'était pas réaliste avec ces données
   (mots isolés, pas de phrases signées naturellement).
2. **Réorientation** vers la **détection d'urgence** : plus réaliste, utile (une personne sourde ou en difficulté
   pour parler peut déclencher une demande d'aide) et évaluable proprement. Le cahier des charges a été réécrit
   en conséquence (`Cahier_des_charges_SignWord_urgence.docx`).
3. **Choix des 7 signes** : on a testé quels mots d'urgence existent dans ASL Citizen (script 09). Absents du
   dataset : `POLICE`, `AMBULANCE`, `EMERGENCY`, `AFRAID`, `DEAD`. Retenus : `HELP`, `FIRE`, `DANGER`, `ACCIDENT`,
   `BLEED`, `SICK`, `PAIN`.
4. **Pas de visage** : décision d'exclure le visage (vie privée, simplicité). Seuls le haut du corps et les mains
   sont utilisés.
5. **Évaluation honnête dès le départ** : découpage par signeur, test fermé, rapports par classe, mesure des
   fausses alarmes et du délai.

## 3. Lexique

| Terme | Sens dans ce projet |
|---|---|
| **Gloss** | Étiquette d'un signe dans ASL Citizen (ex. `HELP`, `FIRE`). Il existe parfois plusieurs signes pour un même mot anglais (`HELP1`, `HELP2`…). |
| **Points clés** (keypoints) | Coordonnées des articulations (corps, doigts) estimées image par image par **MediaPipe Holistic**. Le réseau de neurones ne voit jamais l'image, seulement ces points. |
| **Fenêtre** | Séquence fixe de **48 images** (1,6 s à 30 images/s) donnée au réseau. |
| **Signeur** | Personne qui filme les signes (`P11`, `P37`…). ASL Citizen compte 52 signeurs. |
| **Fold** | Un des 5 groupes de **signeurs** utilisés pour la validation croisée. Un signeur est toujours entier dans un seul fold : on n'évalue jamais un modèle sur quelqu'un qu'il a vu à l'entraînement. Test = fold `-1`. |
| **Développement (dev)** | Signeurs des splits officiels *train* + *val* (folds 0 à 4). Tout le travail de réglage se fait ici. |
| **Test (fermé)** | Signeurs du split officiel *test* (1294 vidéos). À n'ouvrir **qu'une fois**, à la fin. |
| **`other`** | Classe regroupant ≈ 100 mots courants non urgents (14 vidéos `other` pour 1 d'urgence). |
| **`weak`** | Vidéo avec moins de 8 images où une main est détectée. Exclue de l'entraînement seulement. |
| **OOF** (*out-of-fold*) | Probabilités prédites pour chaque vidéo de dev par un modèle qui ne l'a pas vue (fichiers `oof_*.npy`). |
| **Seuil** | Probabilité minimale pour considérer qu'un signe d'urgence est présent. |
| **Persistance (k)** | Nombre de fenêtres consécutives qui doivent dépasser le seuil avant une alerte. |
| **Fausse alarme** | Alerte alors qu'aucun signe d'urgence n'a été fait. |
| **Ensemble** | Moyenne des probabilités de plusieurs réseaux (ici 3 graines aléatoires). |
| **Graine** (*seed*) | Valeur de départ du hasard. Deux entraînements avec des graines différentes donnent des résultats légèrement différents. |

## 4. Vue d'ensemble du pipeline

```
 ASL Citizen (zip distant, 43 Go)           How2Sign (texte seulement)
        │  remotezip : seulement les vidéos utiles        │
        ▼                                                  ▼
  01-04  splits officiels + vocabulaire « other » (data/subset.csv)
        │
  09-11 signes d'urgence → data/clean/emergency_table.csv  (vidéo, classe, signeur, split, fold)
        │
  05    MediaPipe Holistic → data/keypoints/*.npy       (T images × 75 points × 3)
  12    contrôle qualité
  13    normalisation + fenêtres de 48 images → data/clean/dataset_L48.npz
        │
  14-15 référence SVM          16-18 GRU, ablation, analyse d'erreurs, ensemble (5 folds par signeur)
        │
  19    modèles finaux (3 graines) → models/gru_final_s*.pt    + modèles « sans le fold k » (--holdout)
        │
  20-21 flux continu simulé : fenêtre glissante + seuil + persistance → fausses alarmes/heure, délai
        │
  [à faire]  application webcam (confirmation, alerte simulée)  +  évaluation finale sur le test
```

La vision par ordinateur (MediaPipe, pré-entraîné par Google) n'intervient qu'à l'étape 05. **Tout ce qui est
entraîné dans ce projet ne voit que des points clés.**

## 5. Installation

**Prérequis** : Git, **Python 3.12** (développé et testé sous Python 3.12.6 ; les versions exactes des bibliothèques sont dans `requirements.txt`), environ **3 Go** de disque libre, une connexion Internet. Les scripts tournent sur **processeur** (pas besoin de
carte graphique).

**Windows (PowerShell)**

```powershell
git clone https://github.com/imo-ne/SignWrod-.git
cd SignWrod-
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si PowerShell refuse d'activer l'environnement : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.

**macOS / Linux**

```bash
git clone https://github.com/imo-ne/SignWrod-.git
cd SignWrod-
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

**Règle** : toutes les commandes se lancent **depuis la racine du projet, environnement activé**. Les chemins
(`data/...`) sont relatifs à cette racine. Sous Windows, remplacer `/` par `\` dans les commandes de la ligne
de commande ; dans les scripts, `/` fonctionne partout.

Vérification rapide : `python -c "import mediapipe, torch, cv2, sklearn, pandas; print('ok')"`.

## 6. Obtenir les données

Les données ne sont **pas** dans le dépôt (taille, licences). Dossier cible : `data/` (ignoré par git).

**ASL Citizen** (vidéos de mots isolés, 83 406 fichiers, 2 731 signes, 52 signeurs, découpage officiel
signeurs disjoints) — <https://www.microsoft.com/en-us/research/project/asl-citizen/>.
**Inutile de télécharger l'archive de 43 Go** : les scripts 02, 04 et 11 en extraient uniquement les fichiers
voulus à distance (bibliothèque `remotezip`), vers `data/asl_raw/ASL_Citizen/`. Au total : ≈ 3 200 vidéos,
≈ 1,9 Go.

**How2Sign** (transcriptions anglaises uniquement, pas les vidéos) — <https://how2sign.github.io/>.
Utilisé seulement pour classer les mots par fréquence (script 03) et dans les notebooks 07 et 08. Les fichiers
attendus sont `data/how2sign/how2sign_train.csv`, `how2sign_val.csv` et `how2sign_test.csv` (**tabulés, avec une
colonne `SENTENCE`**) ; le script 03 n'utilise que le fichier d'entraînement.

> **Raccourci si How2Sign pose problème** : le pipeline d'urgence (script 10 et suivants) n'a besoin que de
> `data/subset.csv`, produit par le script 03. Demandez ce fichier (et `data/vocab.txt`) à Imane, placez-les
> dans `data/`, et sautez le script 03 (le script 04 est, lui, toujours nécessaire).

## 7. Reproduire le travail, phase par phase

Chaque phase donne : la commande, la durée approximative, ce qu'elle produit et **les chiffres à retrouver**.
Les scripts reprennent là où ils se sont arrêtés (Ctrl+C puis relance) quand c'est dit.

### Phase A — Récupérer les métadonnées et le vocabulaire « other »

```bash
python scripts/01_inspect_zip.py          # (facultatif) liste le contenu du zip distant : 83406 entrées
python scripts/02_get_splits.py           # télécharge train.csv, val.csv, test.csv -> data/asl_raw/ASL_Citizen/splits/
python scripts/03_select_vocab.py         # 100 mots « other » -> data/subset.csv, data/vocab.txt (besoin de How2Sign)
python scripts/04_download_videos.py      # télécharge leurs ≈ 3 000 vidéos (≈ 40 min) ; reprenable
```

À retrouver : script 02 affiche la forme des 3 tableaux et les colonnes ; script 03 affiche « signer overlap 0 »
pour chaque paire de splits (signeurs disjoints) et `100 selected` ; script 04 se termine par `failed: 0`.

### Phase B — Signes d'urgence et tableau de données

```bash
python scripts/09_check_emergency_glosses.py   # (facultatif) quels mots d'urgence existent dans ASL Citizen
python scripts/10_build_table.py               # tableau, classes, folds par signeur
python scripts/11_download_missing.py          # télécharge les vidéos d'urgence manquantes (--limit 5 pour tester)
```

Les signes se choisissent dans `config/emergency_signs.txt` (un gloss par ligne). À retrouver (script 10) :
classes `["other", "accident", "bleed", "danger", "fire", "help", "pain", "sick"]`, **0 signeur partagé** entre
deux folds et entre dev et test, rapport `other/urgence` ≈ 14.

### Phase C — Points clés et fenêtres

```bash
python scripts/05_extract_keypoints.py --limit 10   # test sur 10 vidéos
python scripts/05_extract_keypoints.py              # extraction complète (long : dépend du processeur ; reprenable)
python scripts/12_check_keypoints.py                # rapport qualité -> data/clean/keypoints_quality.csv
python scripts/13_build_arrays.py                   # -> data/clean/dataset_L48.npz
```

À retrouver (script 13) : forme `X = (3241, 48, 49, 3)`, **1947 vidéos de dev** et **1294 de test**.

### Phase D — Modèles (le test reste fermé)

```bash
python scripts/14_baseline_svm.py                # référence SVM (rapide)
python scripts/15_baseline_threshold.py          # courbe détection / fausses alarmes de la référence
python scripts/16_train_gru.py --smoke           # test rapide du GRU (1 fold, 2 époques)
python scripts/16_train_gru.py                   # GRU, 5 folds (≈ 17 min sur processeur)
python scripts/16_train_gru.py --no-aug          # ablation : sans augmentations
python scripts/16_train_gru.py --seed 1          # autres graines : --seed 1 puis --seed 2
python scripts/17_error_analysis.py              # erreurs du GRU ; autre modèle : 17_error_analysis.py data/clean/oof_gru_noaug.npy
python scripts/18_ensemble.py                    # compare les 3 graines et leur moyenne
```

À retrouver : voir les tableaux de la [section 10](#10-résultats-détaillés). Les chiffres peuvent varier de
quelques points selon la machine et la version de PyTorch (voir la section 11 sur le bruit).

### Phase E — Modèles finaux et flux continu

```bash
python scripts/19_train_final.py --smoke         # test rapide
python scripts/19_train_final.py                 # 3 modèles finaux sur tout le dev -> models/gru_final_s{0,1,2}.pt (≈ 12 min)
python scripts/19_train_final.py --holdout       # 5 modèles « sans le fold k » -> models/gru_fold{k}_s0.pt (≈ 12 min)
python scripts/20_stream_probs.py                # flux simulés par signeur -> data/clean/stream_probs.pkl (≈ 30 s)
python scripts/21_stream_eval.py                 # seuil x persistance : détection, fausses alarmes/h, délai
python scripts/21_stream_eval.py --thr 0.7 --k 3 # analyser un autre réglage (origine des fausses alarmes)
```

À retrouver : `38 flux, 1.89 h, 127 signes d'urgence cachés` ; meilleur réglage à ≤ 5 fausses alarmes/h :
**seuil 0,8, persistance 3**.

### Ajouter un signe d'urgence

1. Vérifier qu'il existe dans ASL Citizen (script 09, adapter la liste `CANDIDATES`).
2. Ajouter une ligne dans `config/emergency_signs.txt`.
3. Relancer 10, 11, 05, 12, 13 puis les phases D et E. Les **folds par signeur ne changent pas** (le fichier
   `data/clean/signer_folds.csv` est réutilisé).

## 8. À quoi sert chaque script

| Fichier | Rôle |
|---|---|
| `01_inspect_zip.py` | Se connecte au zip ASL Citizen distant et affiche le nombre d'entrées et les 15 premiers noms. Rien n'est téléchargé. |
| `02_get_splits.py` | Extrait du zip distant les trois fichiers officiels `train.csv`, `val.csv`, `test.csv` (colonnes `Participant ID`, `Video file`, `Gloss`…) vers `data/asl_raw/ASL_Citizen/splits/`. |
| `03_select_vocab.py` | Compte les mots de How2Sign, garde les glosses ASL Citizen d'un seul mot alphabétique, vérifie qu'aucun signeur n'est dans deux splits, exige ≥ 8 vidéos en train, ≥ 3 en val, ≥ 8 en test, puis retient les 100 plus fréquents (mots vides exclus). Écrit `data/subset.csv` et `data/vocab.txt`. |
| `04_download_videos.py` | Télécharge, via `remotezip`, les vidéos de `data/subset.csv` absentes du disque. Reprenable. Une constante `TEST_LIMIT` en tête du fichier permet de tester sur quelques vidéos. |
| `05_extract_keypoints.py` | Passe chaque vidéo dans MediaPipe Holistic (plusieurs processus) et enregistre un `.npy` de forme `(T, 75, 3)` : pose 33 + main gauche 21 + main droite 21. Reprenable ; journal `data/keypoints_log.csv`. |
| `09_check_emergency_glosses.py` | Compte, pour une liste de mots d'urgence candidats (et leurs variantes numérotées), les vidéos par split et le nombre de signeurs. A servi à choisir les 7 signes. |
| `10_build_table.py` | Construit `emergency_table.csv` (une ligne par vidéo : chemin, mot, classe, signeur, split, fold), `classes.json` et `signer_folds.csv` (5 folds équilibrés par signeur, stables). Retire les mots d'urgence de `other`. Affiche les vérifications (signeurs partagés, effectifs par fold). |
| `11_download_missing.py` | Télécharge les vidéos d'urgence manquantes (option `--limit`). |
| `12_check_keypoints.py` | Contrôle qualité : fichiers valides, taux de détection des mains, vidéos « weak ». |
| `13_build_arrays.py` | Normalise (centre = milieu des épaules, échelle = largeur d'épaules), garde 49 points, découpe une fenêtre de 48 images centrée sur l'activité des mains. Écrit `dataset_L48.npz`. |
| `14_baseline_svm.py` | Référence : trajectoires résumées en 8 segments + SVM (noyau RBF). Écrit `oof_svm.csv`. |
| `15_baseline_threshold.py` | Courbe « détection vs fausses alarmes » de la référence (probabilités calibrées) ; figure `reports/baseline_threshold.png`. |
| `16_train_gru.py` | GRU bidirectionnel avec vitesses, échantillonnage équilibré des classes, augmentations. Options : `--smoke`, `--no-aug`, `--seed N`, `--epochs`, `--batch`, `--lr`. Écrit `oof_gru{_noaug}{_sN}.npy` et la courbe de seuil. |
| `17_error_analysis.py` | Stabilité par fold, mots « other » qui déclenchent de fausses alarmes, urgences manquées et vers quelle classe, signeurs les plus concernés. |
| `18_ensemble.py` | Compare les 3 graines et moyenne leurs probabilités (`oof_gru_ens.npy`). |
| `19_train_final.py` | Entraîne les modèles à livrer sur tout le dev (3 graines). Avec `--holdout`, entraîne 5 modèles « sans le fold k » pour tester le flux continu sur des signeurs jamais vus. |
| `20_stream_probs.py` | Pour chaque signeur de dev, colle ses vidéos bout à bout (avec un blanc entre elles), fait glisser la fenêtre (pas de 4 images) et calcule les probabilités avec le modèle qui n'a pas vu ce signeur. |
| `21_stream_eval.py` | Applique seuil et persistance, compte détectées / confondues / manquées, fausses alarmes **par heure** et délai de détection ; analyse l'origine des fausses alarmes. |
| `00_check_setup.py` | Vérifie que l'installation est complète (fichiers, archive de données, chargement des 3 modèles) sans rien entraîner ni ouvrir le test. |
| `sw_utils.py` | Fonctions communes : augmentations, construction des entrées du réseau, rapports d'évaluation, courbes de seuil. Ordre des 49 points : 0 nez · 1-2 épaules G/D · 3-4 coudes · 5-6 poignets · 7-27 main gauche · 28-48 main droite. |
| `sw_model.py` | Le réseau GRU et le chargement / la moyenne des modèles sauvegardés. |
| `sw_stream.py` | Fenêtre glissante, porte « au moins 8 images avec une main », normalisation d'une fenêtre, **`AlertDetector`** (seuil + persistance + silence après alerte). Réutilisable tel quel par une application temps réel. |
| `06_explore_asl.ipynb` | Exploration d'ASL Citizen : colonnes, types, doublons, signeurs, durées. |
| `07_explore_how2sign.ipynb` | Exploration des transcriptions How2Sign. |
| `08_clean_data.ipynb` | Nettoyage des transcriptions (idée initiale de prédiction du mot suivant) : fichiers `how2sign_*.csv` et `lm_vocab.txt` dans `data/clean/`. |
| `config/emergency_signs.txt` | Liste des signes d'urgence. |

## 9. Organisation des dossiers et formats de fichiers

```
config/emergency_signs.txt
scripts/                  scripts numérotés (00_check_setup.py : vérifie l'installation), sw_*.py et notebooks 06-08
reports/                  figures et comptages
data/                     (vidéos, points clés et dataset_L48.npz non versionnés ; petits fichiers de data/clean/ versionnés)
  asl_raw/ASL_Citizen/splits/{train,val,test}.csv      métadonnées officielles
  asl_raw/ASL_Citizen/videos/*.mp4                     vidéos téléchargées
  how2sign/                                            transcriptions
  subset.csv, vocab.txt                                mots « other » (script 03)
  keypoints/<video>.npy, keypoints_log.csv             points clés bruts
  clean/emergency_table.csv, classes.json, signer_folds.csv, keypoints_quality.csv
  clean/dataset_L48.npz                                fenêtres normalisées
  clean/oof_*.npy|csv, threshold_curve*.csv, stream_probs.pkl     sorties d'évaluation
models/                   gru_final_s*.pt (livrés) et gru_fold{k}_s*.pt (évaluation en continu)
```

- **`data/keypoints/*.npy`** : `(T, 75, 3)` en float32. Lignes 0-32 : pose ; 33-53 : main gauche ; 54-74 : main
  droite. Colonnes : x, y (0-1, relatifs à l'image), z (profondeur relative). Un point non détecté vaut `(0, 0, 0)`.
- **`dataset_L48.npz`** : `X (3241, 48, 49, 3)` points normalisés (0 = non détecté, valeurs bornées à ±4) ;
  `hands (n, 48, 2)` présence main gauche / droite ; `valid (n, 48)` images réellement filmées ;
  `y` classe ; `fold` (−1 = test) ; `split`, `signer`, `label`, `keypoint_file`, `weak`.
- **`emergency_table.csv`** : `zip_path, word, label, class_id, signer, split, fold, keypoint_file`.
- **Modèles `.pt`** : poids PyTorch + moyenne / écart-type de normalisation + noms des classes. Se chargent avec
  `sw_model.load_ensemble`.

## 10. Résultats détaillés

Jeu de développement : **1947 vidéos**, dont **127 d'urgence** (18 ou 19 par signe) et 1820 `other`. Folds par
signeur (7 à 8 signeurs par fold). Les chiffres « reconnues » = signes d'urgence dont la classe la plus probable
est la bonne ; « fausses alarmes » = vidéos `other` classées comme une urgence.

### Modèles sur vidéos isolées (validation croisée par signeur)

| Modèle | Urgences reconnues | Fausses alarmes (par vidéo `other`) |
|---|---|---|
| SVM sur trajectoires (référence) | 45,7 % | 0,11 % |
| GRU, graine 0 | 77,2 % | 0,99 % (18/1820) |
| GRU, graine 1 | 81,1 % | 0,60 % (11/1820) |
| GRU, graine 2 | 78,7 % | 0,49 % (9/1820) |
| GRU sans augmentations (graine 0) | 72,4 % | 0,49 % (9/1820) |
| **Ensemble des 3 graines** | **80,3 %** | **0,27 %** (5/1820) |

Rappel par signe, ensemble : `accident` 0,89 · `help` 0,89 · `danger` 0,84 · `sick` 0,83 · `pain` 0,78 ·
`bleed` 0,72 · `fire` 0,67.

### Détection en continu (flux simulés, signeurs jamais vus)

38 flux, **1,89 h**, 127 signes cachés ; un seul modèle par signeur (pessimiste par rapport à l'ensemble).

| Seuil | Persistance | Détectées | Fausses alarmes / h | Délai médian |
|---|---|---|---|---|
| 0,5 | 1 | 78,7 % | 31,2 | 0,53 s |
| 0,5 | 3 | 81,1 % | 11,1 | 0,80 s |
| **0,8** | **3** | **78,0 %** | **4,8** | **0,87 s** |
| 0,9 | 4 | 70,1 % | 1,1 | 1,00 s |

Au réglage retenu (0,8 / 3) : confondues 3,1 %, manquées 18,9 %, délai p90 1,37 s.

### Ce que ces chiffres disent (et ne disent pas)

- Avec 127 vidéos d'urgence, **une vidéo vaut 0,8 point** : une différence de 2 à 3 points n'est **pas**
  significative. La graine seule fait varier la reconnaissance de 77 % à 81 %.
- Les **augmentations** ne changent presque rien à fausses alarmes égales (78,0 % contre 76,4 % à 1 % de fausses
  alarmes) : elles déplacent surtout le point de fonctionnement.
- L'**ensemble** réduit surtout les fausses alarmes (5 au lieu de 9 à 18) : chaque réseau se trompe sur des mots
  différents.
- Les erreurs sont presque toutes des urgences prises pour `other` (le modèle est prudent) ; les confusions entre
  deux signes d'urgence sont rares.
- **Fausses alarmes en continu** (9 au réglage 0,8 / 3) : 4 pendant le geste d'un mot ordinaire (`place`, `most`,
  `head`, `pull`), 5 sur des fenêtres à cheval sur le début ou la fin d'un mot (`hands`, `next`, `even`), dont
  5 sur 9 déclenchent `bleed`. Aucune ne vient d'un repos complet ; elles viennent de 8 signeurs différents.
  Échantillon trop petit pour régler un seuil par signe.
- Les flux sont faits de **mots isolés collés** : le taux par heure est un ordre de grandeur, pas la valeur en
  conversation réelle.

## 11. Règles à respecter pour continuer

1. **Ne jamais utiliser le test** (`fold == -1`, split `test`) pour choisir un réglage, un modèle ou un seuil. Il
   s'ouvre **une seule fois**, à la fin, avec le modèle et les réglages déjà figés.
2. **Ne pas modifier `data/clean/signer_folds.csv`** : les folds par signeur garantissent qu'on n'évalue jamais
   sur un signeur vu à l'entraînement.
3. **Garder les vidéos `weak` hors de l'entraînement** (mais pas de la validation).
4. **Comparer avec plusieurs graines** avant de conclure qu'une idée améliore le modèle (bruit de ± 2 à 4 points).
5. Regarder les **rapports par classe** et les fausses alarmes, jamais l'exactitude globale (14 vidéos `other`
   pour 1 d'urgence : un modèle qui répond toujours `other` aurait 93 %).
6. Choisir seuil et persistance **sur le développement** (script 21), jamais sur le test.
7. Les modèles de `--holdout` servent à **évaluer** ; ceux de `gru_final_s*` à **livrer**. Ne pas les mélanger.

## 12. Problèmes fréquents

| Symptôme | Cause / solution |
|---|---|
| `Activate.ps1 ... l'exécution de scripts est désactivée` | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `No matching distribution found for mediapipe==0.10.14` | Version de Python non prise en charge par cette version de MediaPipe : essayer Python 3.10 ou 3.11. |
| `ModuleNotFoundError: sw_utils` (ou `sw_model`, `sw_stream`) | Lancer les scripts avec `python scripts/xx.py` depuis la racine ; ces modules sont dans `scripts/`. |
| `FileNotFoundError: data/how2sign/how2sign_train.csv` | Il manque How2Sign : voir le raccourci de la section 6. |
| `FileNotFoundError: data/subset.csv` | Lancer le script 03 (ou récupérer le fichier). |
| Téléchargement interrompu / erreur réseau (scripts 04, 11) | Relancer : les vidéos déjà présentes sont ignorées. |
| Script 05 très long | Normal ; il est reprenable (Ctrl+C puis relance). Option `--workers N` pour le nombre de processus. |
| Résultats un peu différents de ceux du README | Normal (graines, versions de bibliothèques) tant que les ordres de grandeur sont les mêmes. |
| `pip install -r requirements.txt` échoue sur une version précise | Retirer les `==version` du fichier (ou de la ligne concernée) et réinstaller ; vérifier ensuite que les résultats restent du même ordre. |
| `warning: LF will be replaced by CRLF` (git, Windows) | Sans importance. |

## 13. Pour continuer : ce qu'il reste à faire

**Étape 7 — Application temps réel (non réalisée).** Conception prévue, déjà éprouvée en simulation :
1. Lire la caméra et appliquer MediaPipe Holistic image par image (même extraction que le script 05 ; garder
   la même `model_complexity`).
2. **Rééchantillonner à 30 images/s virtuelles** : une webcam lente ne doit pas allonger les gestes, car le réseau
   attend 1,6 s de geste.
3. Toutes les 4 images (≈ 7,5 fois par seconde) : prendre les 48 dernières images, appliquer la porte « mains
   présentes », normaliser (`sw_stream.normalize_window`), calculer la moyenne des 3 modèles
   (`sw_model.load_ensemble`) et passer le résultat à `sw_stream.AlertDetector` (seuil 0,8, persistance 3,
   silence ≈ 2 s après une alerte).
4. À l'alerte : afficher « Signe détecté : X — confirmer ? » ; **confirmation obligatoire** ; sans réponse
   (≈ 10 s), annuler. Après « oui » : afficher le service qui *serait* prévenu (jamais d'appel réel), et noter
   la décision dans un journal.
5. Penser que les points clés d'une webcam diffèrent de ceux des vidéos d'entraînement : tester sur plusieurs
   personnes et éclairages.

**Étape 7b — Aide sourcée.** Petit glossaire / fiches de conseils associées à chaque signe, avec des **sources
officielles vérifiées** (ne rien inventer).

**Étape 8 — Évaluation finale (une seule fois).**
- Entraîner/figer le modèle final (`19_train_final.py`), puis évaluer **une fois** sur le test (fold −1) : rapport
  par classe, confusions, fausses alarmes.
- Mesurer les **fausses alarmes par heure** sur ≥ 10 minutes d'enregistrement continu **sans urgence** (vrai
  comportement : repos, gestes parasites, conversation).
- Mesurer le **délai** de détection, tester la **calibration** des probabilités.
- Enregistrer des clips webcam avec consentement (données « hors distribution »).

**Pistes d'amélioration** (non testées) : fenêtre de 64 images ; davantage de graines dans l'ensemble ; ajouter des
exemples « difficiles » dans `other` (mots proches, transitions) ; entraîner en utilisant aussi les ≈ 100 autres
signes comme classes auxiliaires ; ajouter des signes (nécessite d'enregistrer ses propres vidéos pour `POLICE`,
`AMBULANCE`, `EMERGENCY`, absents d'ASL Citizen) ; compléter le cahier des charges avec les résultats.

## 14. Limites connues

- **Peu de données d'urgence** : ≈ 18 vidéos par signe en dev, 11 à 14 en test → grande incertitude.
- **Signes isolés** : ASL Citizen filme des mots seuls, pas des phrases signées naturellement.
- **`other` sans conversation réelle** : pas de vrais moments de repos, de transitions ou de gestes parasites.
- **Fausses alarmes mesurées** par clip ou sur des flux de mots collés, pas encore en continu naturel.
- **Aucun essai sur webcam** à ce jour.
- La **confirmation par l'utilisateur est obligatoire** dans la conception : sans réponse, pas d'alerte.

## 15. Données, licences, auteurs

Chaque jeu de données a ses propres conditions d'utilisation (ASL Citizen : Microsoft Research ; How2Sign :
CC BY-NC 4.0, usage non commercial) ; ils ne sont pas redistribués ici. MediaPipe est un logiciel de Google.
Licence du code : à définir.

Auteurs : **Imane** et **Saad Halal**.
