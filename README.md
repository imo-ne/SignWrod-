# SignWord — détecter des signes d'urgence en langue des signes (ASL)

Projet de fin d'année de **Imane** et **Saad Halal**.
⚠️ Démonstration académique : **aucune alerte réelle n'est envoyée** (en France : 112, et 114 par SMS pour les personnes sourdes ou malentendantes).

## Le projet en bref

- **But** : repérer, dans une vidéo ou une webcam, 7 signes ASL d'urgence — `HELP`, `FIRE`, `DANGER`, `ACCIDENT`, `BLEED`, `SICK`, `PAIN` — parmi tous les autres mots (classe `other`). L'idée finale : l'utilisateur **confirme**, puis une alerte **simulée** s'affiche.
- **Méthode** : une IA toute faite (MediaPipe) transforme la vidéo en points du corps et des mains ; un petit réseau de neurones (GRU) lit ces points sur 1,6 seconde et dit quel signe est fait. On moyenne 3 réseaux.
- **Où on en est** : la **détection est finie et évaluée**. **Reste à faire** : l'application webcam (confirmation + alerte simulée) et l'évaluation finale sur le jeu de test.

## Ce qu'on a fait, étape par étape (et pourquoi)

| # | Ce qu'on a fait | Pourquoi | Scripts |
|---|---|---|---|
| 1 | **Choisir les signes** : on a regardé quels mots d'urgence existent dans le jeu de données ASL Citizen. 7 retenus ; `POLICE`, `AMBULANCE`, `EMERGENCY` n'existent pas. | Un modèle ne peut apprendre que ce qui est dans les données. | `09`, `config/emergency_signs.txt` |
| 2 | **Préparer les données** : télécharger seulement les vidéos utiles, ajouter ≈ 100 mots non urgents (classe `other`), répartir les personnes filmées en 5 groupes. | `other` apprend au modèle à ne pas crier à l'urgence pour n'importe quel signe. Les groupes sont faits **par personne** pour tester sur des gens que le modèle n'a jamais vus. | `01`–`04`, `10`, `11` |
| 3 | **Extraire les points clés** (corps + mains, sans le visage) avec MediaPipe. | Le réseau ne voit que des points : plus léger, moins sensible au décor, rien d'identifiable. | `05`, `12` |
| 4 | **Normaliser et découper** en fenêtres de 48 images (1,6 s). | Même position et même taille pour tout le monde ; taille fixe pour le réseau. | `13` |
| 5 | **Entraîner et comparer** : un modèle simple (SVM) comme référence, puis le GRU, plusieurs graines, un ensemble de 3. | Savoir si le GRU apporte vraiment quelque chose ; l'ensemble réduit les fausses alarmes. | `14`–`19` |
| 6 | **Simuler le temps réel** : une fenêtre glisse sur un flux, avec un seuil (0,8) et une persistance (3 fenêtres de suite). | Une caméra n'a ni début ni fin : il faut mesurer les fausses alarmes **par heure** et le **délai**. | `20`, `21` |

**Résultats** (sur des personnes jamais vues, jeu de développement) :

| | Signes d'urgence reconnus | Fausses alarmes |
|---|---|---|
| Modèle simple (référence) | 46 % | 0,1 % des vidéos |
| **Ensemble de 3 GRU** | **80 %** | **0,3 %** des vidéos |
| En flux continu (seuil 0,8 / persistance 3) | 78 % | ≈ 5 par heure, détection en 0,9 s en moyenne |

⚠️ Il n'y a que 127 vidéos d'urgence : **1 vidéo = 0,8 point**. Un écart de 2 ou 3 points ne veut rien dire. Les flux simulés sont des mots isolés collés bout à bout, pas une vraie conversation.

## Faire marcher le projet sur ton ordinateur

**Il te faut** : Git, **Python 3.12**, 3 Go de disque, Internet. **Rien à entraîner, rien à retélécharger** : les modèles sont dans le dépôt, les gros fichiers dans une archive.

**1. Récupérer le projet et installer** (Windows PowerShell ; sous Mac/Linux : `python3` et `source .venv/bin/activate`)

```powershell
git clone https://github.com/imo-ne/SignWrod-.git
cd SignWrod-
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**2. Télécharger les données** : [signword_data.zip](LIEN_A_AJOUTER) (163 Mo). Mets-le dans le dossier du projet, puis :

```powershell
tar -xf signword_data.zip
```

**3. Vérifier que tout est prêt**

```powershell
python scripts/00_check_setup.py
```

La dernière ligne doit être **« Tout est prêt »**. Sinon, le script dit ce qui manque.

## Ce qu'il reste à faire

1. **Application webcam** : lire la caméra, extraire les points avec MediaPipe, les donner aux 3 modèles (`models/gru_final_s*.pt`) toutes les 4 images, appliquer le seuil et la persistance (déjà codés dans `scripts/sw_stream.py`, classe `AlertDetector`), puis afficher « Signe détecté : X — confirmer ? ». Pas de réponse au bout de 10 s = alerte annulée. Après « oui » : afficher le service qui *serait* prévenu (jamais d'appel réel). Attention : une webcam peut être plus lente que 30 images/s, il faut rééchantillonner.
2. **Aide sourcée** : quelques fiches de conseils par signe, avec des sources officielles vérifiées.
3. **Évaluation finale** : ouvrir le jeu de test **une seule fois** ; mesurer les fausses alarmes sur ≥ 10 minutes d'enregistrement sans urgence ; tester sur des vidéos webcam (avec consentement).

## 3 règles à ne pas casser

1. **Ne jamais utiliser le jeu de test** (`fold == -1`) pour choisir un réglage. Il s'ouvre une fois, à la fin.
2. **Ne pas modifier** `data/clean/signer_folds.csv` : c'est ce qui garantit qu'on teste sur des personnes inconnues du modèle.
3. **Refaire l'expérience avec plusieurs graines** avant de dire qu'une idée améliore le modèle (le hasard seul fait varier le résultat de ± 2 à 4 points).

## Si ça ne marche pas

| Problème | Solution |
|---|---|
| PowerShell refuse d'activer l'environnement | `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` |
| `pip install` échoue sur une version | Retirer les `==version` dans `requirements.txt` et réessayer |
| `00_check_setup.py` dit qu'un fichier manque | Faire `git pull` ; pour les gros fichiers, bien dézipper l'archive **à la racine du projet** |
| `ModuleNotFoundError` | Environnement pas activé (l'invite doit commencer par `(.venv)`) |

## Les scripts, en une ligne chacun

<details>
<summary>Afficher la liste</summary>

| Script | Rôle |
|---|---|
| `00_check_setup.py` | Vérifie que l'installation est complète |
| `01_inspect_zip.py` | Regarde le contenu de l'archive ASL Citizen en ligne, sans la télécharger |
| `02_get_splits.py` | Récupère les fichiers officiels train / val / test |
| `03_select_vocab.py` | Choisit les ≈ 100 mots `other` (avec les transcriptions How2Sign) |
| `04_download_videos.py` | Télécharge les vidéos de ces mots |
| `05_extract_keypoints.py` | Vidéos → points clés MediaPipe (corps + mains) |
| `09_check_emergency_glosses.py` | Cherche quels mots d'urgence existent dans le jeu de données |
| `10_build_table.py` | Tableau des vidéos, classes, groupes de personnes (folds) |
| `11_download_missing.py` | Télécharge les vidéos d'urgence manquantes |
| `12_check_keypoints.py` | Contrôle qualité des points clés |
| `13_build_arrays.py` | Normalise et découpe en fenêtres de 48 images |
| `14_baseline_svm.py`, `15_baseline_threshold.py` | Modèle de référence (SVM) et sa courbe détection / fausses alarmes |
| `16_train_gru.py` | Entraîne le GRU avec validation par personne |
| `17_error_analysis.py` | Où le modèle se trompe (mots, personnes) |
| `18_ensemble.py` | Compare les graines et leur moyenne |
| `19_train_final.py` | Modèles finaux ; avec `--holdout`, modèles pour tester le flux continu |
| `20_stream_probs.py`, `21_stream_eval.py` | Flux continu simulé : seuil, persistance, fausses alarmes par heure, délai |
| `sw_utils.py`, `sw_model.py`, `sw_stream.py` | Fonctions communes, réseau GRU, détecteur d'alertes |
| `06`, `07`, `08` (notebooks) | Exploration et nettoyage des données du début du projet |

</details>

## Pour aller plus loin

📘 **[Guide détaillé](docs/GUIDE_DETAILLE.md)** : lexique, refaire tout le travail pas à pas (avec les chiffres à retrouver), formats de fichiers, résultats détaillés, limites. À lire seulement si besoin.

Les jeux de données ont leurs propres licences (ASL Citizen : Microsoft Research ; How2Sign : CC BY-NC 4.0) ; ils ne sont pas redistribués ici, sauf l'archive de travail ci-dessus (à usage académique : vérifier les conditions avant de rendre le dépôt public).
