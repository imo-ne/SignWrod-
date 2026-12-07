# SignWord — détection de signes d'urgence en langue des signes américaine (ASL)

Projet de fin d'année (PFA) réalisé par **Imane** et **Saad Halal**.

> ⚠️ **Ce projet est une démonstration académique.** Aucune alerte réelle n'est envoyée : l'application
> affiche seulement le service qui *serait* prévenu. Elle ne remplace en aucun cas un moyen de
> communication d'urgence fiable (en France : **112**, et **114** par SMS/fax pour les personnes sourdes
> ou malentendantes).

## 1. Objectif

Détecter, dans un flux vidéo (webcam), quelques **signes ASL d'urgence** et déclencher une alerte
**seulement après confirmation de l'utilisateur** :

```
caméra ─► points clés (MediaPipe) ─► fenêtre glissante de 1,6 s ─► modèle GRU (ensemble de 3)
        ─► seuil de probabilité ─► persistance (k fenêtres de suite) ─► « Confirmer ? »
        ─► alerte SIMULÉE (service qui serait prévenu)
```

Les **7 signes** détectés (classe « other » = tous les autres mots) :
`HELP`, `FIRE`, `DANGER`, `ACCIDENT`, `BLEED`, `SICK`, `PAIN`.
La liste est dans `config/emergency_signs.txt` : ajouter une ligne puis relancer le script 10 ajoute un signe.

Le projet est parti d'une idée de reconnaissance de mots isolés + prédiction du mot suivant
(ASL Citizen + transcriptions How2Sign), puis a été **réorienté** vers la détection d'urgence, plus réaliste
et défendable. Le cahier des charges à jour est dans le dépôt (`Cahier_des_charges_SignWord_urgence.docx`).

## 2. Où en est-on ?

| Étape | Contenu | État |
|---|---|---|
| 1 | Choix des signes d'urgence présents dans ASL Citizen | ✅ fait |
| 2 | Préparation des données (tableau, classes, folds par signeur) | ✅ fait |
| 3 | Extraction des points clés (MediaPipe Holistic : pose + 2 mains) | ✅ fait |
| 4 | Normalisation et fenêtres de 48 images | ✅ fait |
| 5 | Modèles : SVM (référence), GRU, ablation, erreurs, ensemble, modèles finaux | ✅ fait |
| 6 | Détection en continu : fenêtre glissante, seuil, persistance, fausses alarmes/heure, délai | ✅ fait |
| 7a | Application temps réel avec confirmation et alerte simulée (`22_live_app.py`) | ✍️ écrite, **pas encore testée** sur une vraie caméra |
| 7b | Aide sourcée (glossaire / fiches de conseils) | ⏳ à faire |
| 8 | Évaluation finale : test ouvert **une seule fois**, enregistrements continus, vidéos webcam consenties | ⏳ à faire |

## 3. Résultats (jeu de développement, signeurs jamais vus)

Les 5 folds sont construits **par signeur** : un signeur n'apparaît jamais à la fois dans l'entraînement et
dans la validation. Le jeu de **test** (1294 vidéos) est resté **fermé** jusqu'ici.
Données de développement : 1947 vidéos dont 127 d'urgence (≈ 18 par signe).

| Modèle | Urgences reconnues | Fausses alarmes (par vidéo « other ») |
|---|---|---|
| SVM sur trajectoires (référence) | 45,7 % | 0,11 % |
| GRU bidirectionnel, 1 graine | 77,2 % à 81,1 % selon la graine | 0,49 % à 0,99 % |
| GRU sans augmentations (ablation) | 72,4 % | 0,49 % |
| **Ensemble de 3 GRU** | **80,3 %** | **0,27 %** (5 sur 1820) |

Détection **en continu** (flux simulés de 1,89 h, 127 signes cachés, un modèle par signeur jamais vu,
réglage retenu : **seuil 0,8, persistance 3**) :

| Détectées | Confondues avec un autre signe | Manquées | Fausses alarmes | Délai médian |
|---|---|---|---|---|
| 78,0 % | 3,1 % | 18,9 % | 4,8 par heure | 0,87 s (90 % sous 1,4 s) |

Lecture honnête de ces chiffres :
- avec 127 vidéos d'urgence, **une vidéo vaut 0,8 point** : un écart de 2 à 3 points n'est pas significatif ;
- le hasard de l'entraînement (graine) fait varier la reconnaissance de 77 % à 81 % ;
- les erreurs sont presque toujours des urgences prises pour « other » (manquées), très rarement des
  confusions entre deux signes d'urgence ;
- les flux simulés sont faits de **mots isolés collés bout à bout** : le taux de fausses alarmes par heure est un
  ordre de grandeur, pas la valeur réelle en conversation. Le vrai test continu est prévu à l'étape 8.

## 4. Structure du dépôt

```
config/emergency_signs.txt        liste des signes d'urgence (un par ligne)
scripts/                          tous les scripts numérotés + modules sw_*.py
notebooks/                        exploration et nettoyage des données (06 à 08)
reports/                          figures (courbe détection / fausses alarmes)
Cahier_des_charges_SignWord_urgence.docx
requirements.txt
```

Non versionnés (voir `.gitignore`) : `data/` (vidéos, points clés, tableaux), `models/` (poids entraînés), `.venv/`.

## 5. Installation (Windows, PowerShell)

```powershell
git clone https://github.com/imo-ne/SignWrod-.git
cd SignWrod-
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si PowerShell refuse d'activer l'environnement : `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`.
Toutes les commandes ci-dessous se lancent **depuis la racine du projet, environnement activé**.

## 6. Reproduire le travail, étape par étape

**Données à obtenir** (non incluses, voir les conditions d'utilisation de chacune) :
- **ASL Citizen** (vidéos de mots isolés, signeurs identifiés, découpage officiel signeurs disjoints) :
  <https://www.microsoft.com/en-us/research/project/asl-citizen/>. L'archive fait ≈ 43 Go : on n'en télécharge
  que les vidéos utiles grâce à `remotezip` (scripts 04 et 11).
- **How2Sign** (transcriptions anglaises uniquement, pour l'idée initiale de prédiction du mot suivant) :
  <https://how2sign.github.io/>.

**Préparation de la liste de mots (scripts 01 à 04)** : chaque script décrit son usage dans son en-tête.
Ils inspectent l'archive ASL Citizen, récupèrent les découpages officiels dans `data/asl_raw/ASL_Citizen/splits`,
choisissent le vocabulaire « other » dans `data/subset.csv` et téléchargent ses vidéos.

**Signes d'urgence et tableau de données**

```powershell
python .\scripts\09_*.py                       # (facultatif) repère quels mots d'urgence existent dans le dataset
python .\scripts\10_build_table.py             # tableau des vidéos, classes, folds par signeur
python .\scripts\11_download_missing.py        # télécharge les vidéos d'urgence manquantes (--limit 5 pour tester)
```

(Remplacez `09_*.py` par le nom exact du script 09.)

**Points clés, fenêtres**

```powershell
python .\scripts\05_extract_keypoints.py --limit 10   # test sur 10 vidéos
python .\scripts\05_extract_keypoints.py              # extraction complète (reprenable avec Ctrl+C puis relance)
python .\scripts\12_check_keypoints.py                # rapport de qualité (mains détectées, vidéos « weak »)
python .\scripts\13_build_arrays.py                   # fenêtres normalisées -> data/clean/dataset_L48.npz
```

**Modèles et évaluation (le test reste fermé)**

```powershell
python .\scripts\14_baseline_svm.py                   # référence SVM
python .\scripts\15_baseline_threshold.py             # courbe détection / fausses alarmes de la référence
python .\scripts\16_train_gru.py --smoke              # test rapide
python .\scripts\16_train_gru.py                      # GRU, 5 folds (~17 min)
python .\scripts\16_train_gru.py --no-aug             # ablation sans augmentations
python .\scripts\16_train_gru.py --seed 1             # autres graines (--seed 2)
python .\scripts\17_error_analysis.py                 # d'où viennent les erreurs (argument : fichier oof_*.npy)
python .\scripts\18_ensemble.py                       # moyenne des 3 graines
python .\scripts\19_train_final.py                    # 3 modèles finaux sur tout le développement -> models/
```

**Détection en continu**

```powershell
python .\scripts\19_train_final.py --holdout          # 5 modèles « sans le fold k » (~15 min)
python .\scripts\20_stream_probs.py                   # flux simulés, probabilités fenêtre par fenêtre
python .\scripts\21_stream_eval.py                    # seuil x persistance : détection, fausses alarmes/h, délai
python .\scripts\21_stream_eval.py --thr 0.7 --k 3    # analyser un autre réglage
```

**Application temps réel (écrite, non testée sur caméra)**

```powershell
python .\scripts\22_live_app.py                       # webcam ; O = confirmer, N = refuser, Q = quitter
python .\scripts\22_live_app.py --video <fichier.mp4> --auto-confirm yes --no-display   # test sur un fichier
```

## 7. À quoi sert chaque script

| Fichier | Rôle |
|---|---|
| `01_*.py` | Inspecte le contenu de l'archive ASL Citizen sans la télécharger en entier |
| `02_*.py` | Récupère les découpages officiels train / val / test (signeurs disjoints) |
| `03_*.py` | Choisit les mots « other » (≈ 100 mots courants, hors mots vides) → `data/subset.csv` |
| `04_*.py` | Télécharge les vidéos du sous-ensemble |
| `05_extract_keypoints.py` | MediaPipe Holistic : points du corps et des deux mains pour chaque vidéo (`.npy`, reprenable) |
| `09_*.py` | Liste les mots d'urgence candidats présents dans le dataset |
| `10_build_table.py` | Construit `emergency_table.csv`, `classes.json`, `signer_folds.csv` (folds par signeur) |
| `11_download_missing.py` | Télécharge seulement les vidéos manquantes (via `remotezip`) |
| `12_check_keypoints.py` | Contrôle qualité des points clés, signale les vidéos « weak » (< 8 images avec une main) |
| `13_build_arrays.py` | Normalise (épaules, 49 points) et découpe des fenêtres de 48 images → `dataset_L48.npz` |
| `14_baseline_svm.py` | Référence : SVM sur trajectoires résumées en 8 segments |
| `15_baseline_threshold.py` | Courbe détection / fausses alarmes de la référence |
| `16_train_gru.py` | GRU bidirectionnel validé sur 5 folds par signeur (options `--smoke`, `--no-aug`, `--seed`) |
| `17_error_analysis.py` | Stabilité par fold, mots qui déclenchent de fausses alarmes, urgences manquées, signeurs concernés |
| `18_ensemble.py` | Compare les graines et leur moyenne (ensemble de 3) |
| `19_train_final.py` | Entraîne les modèles finaux (3 graines, tout le développement) ou, avec `--holdout`, 5 modèles « sans le fold k » |
| `20_stream_probs.py` | Simule un flux continu par signeur et calcule les probabilités à chaque fenêtre |
| `21_stream_eval.py` | Choisit seuil et persistance : détection, confusions, fausses alarmes par heure, délai, origine des fausses alarmes |
| `22_live_app.py` | Application webcam : détection → confirmation → alerte simulée, journal `data/alerts_log.csv` |
| `sw_utils.py` | Fonctions communes : augmentations, entrées du réseau, rapports d'évaluation |
| `sw_model.py` | Réseau GRU et chargement de l'ensemble |
| `sw_stream.py` | Fenêtre glissante, porte « mains présentes », détecteur d'alertes (seuil + persistance) |
| `sw_live.py` | Rééchantillonnage temps réel et machine à états de la confirmation |
| `notebooks/06_explore_asl.ipynb` | Exploration d'ASL Citizen (colonnes, doublons, signeurs, durées) |
| `notebooks/07_explore_how2sign.ipynb` | Exploration des transcriptions How2Sign |
| `notebooks/08_clean_data.ipynb` | Nettoyage des transcriptions (idée initiale de prédiction du mot suivant) |

## 8. Choix de conception et limites

- **Seule la vision par ordinateur pré-entraînée (MediaPipe) travaille sur les images.** Les modèles entraînés
  ne voient que des points clés : plus léger, moins sensible au fond et à l'éclairage, et rien d'identifiable
  (visage exclu volontairement).
- **Évaluation honnête** : folds par signeur, test fermé jusqu'à l'étape 8, rapports par classe (l'exactitude
  globale n'a aucun sens avec 14 vidéos « other » pour 1 d'urgence), seuil choisi sur le développement.
- **Peu de données d'urgence** : ≈ 18 vidéos par signe en développement, 11 à 14 en test.
- **Fausses alarmes mesurées par clip ou sur des flux de mots collés**, pas en conversation naturelle. Le « other »
  ne contient pas encore de vrais moments de repos ou de transitions.
- **Signes isolés** : ASL Citizen filme des mots isolés, pas des phrases signées naturellement.
- **L'application temps réel n'a pas été validée sur caméra** à ce jour ; les points clés d'une webcam diffèrent
  de ceux des vidéos d'entraînement (étape 8).
- La confirmation par l'utilisateur est **obligatoire** : sans réponse, l'alerte est annulée.

## 9. Prochaines étapes

1. Tester l'application temps réel sur webcam, puis étape 7b : aide sourcée (glossaire et fiches de conseils
   avec sources vérifiées).
2. Étape 8 : ouvrir le jeu de test **une seule fois**, mesurer les fausses alarmes par heure sur ≥ 10 minutes
   d'enregistrement continu sans urgence, enregistrer des vidéos webcam avec consentement.
3. Pistes : fenêtre plus longue (64 images), plusieurs graines supplémentaires, signes d'urgence supplémentaires
   (POLICE, AMBULANCE… absents du dataset), exemples « difficiles » dans « other ».

## 10. Données et licences

Chaque jeu de données a ses propres conditions d'utilisation (ASL Citizen : Microsoft Research ; How2Sign :
CC BY-NC 4.0, usage non commercial). Ils ne sont pas redistribués ici. Licence du code : à définir.
