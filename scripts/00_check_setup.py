"""
Vérifie que le projet est prêt pour continuer SANS rien réentraîner.

    python scripts/00_check_setup.py

Contrôle : fichiers du dépôt (modèles, tableaux), archive de données (fenêtres + points clés),
chargement des 3 modèles finaux, formes des tableaux. N'écrit rien et n'ouvre pas le test.
"""
import glob
import json
import os
import sys

import numpy as np

CLASSES = ["other", "accident", "bleed", "danger", "fire", "help", "pain", "sick"]
SMALL = [
    "config/emergency_signs.txt", "data/subset.csv", "data/vocab.txt",
    "data/clean/classes.json", "data/clean/emergency_table.csv", "data/clean/signer_folds.csv",
    "data/clean/keypoints_quality.csv", "data/clean/stream_probs.pkl", "data/clean/oof_gru_ens.npy",
]
BIG = ["data/clean/dataset_L48.npz"]
problems = []


def check(ok, label, fix=""):
    print(("  ok   " if ok else "  MANQUE ") + label)
    if not ok:
        problems.append(fix or label)
    return ok


print("1. Fichiers du dépôt (petits)")
for f in SMALL:
    check(os.path.exists(f), f, f"{f} : fichier absent. Faire `git pull`, ou le récupérer auprès d'Imane.")
models = sorted(glob.glob("models/gru_final_s*.pt"))
check(len(models) == 3, f"models/gru_final_s*.pt ({len(models)} trouvés sur 3)",
      "Modèles finaux absents : `git pull`, ou les récupérer auprès d'Imane (sinon : python scripts/19_train_final.py).")

print("\n2. Archive de données (gros fichiers, hors dépôt)")
for f in BIG:
    check(os.path.exists(f), f, f"{f} : absent. Télécharger l'archive signword_data.zip (lien dans le README, section 1bis) "
                                "et la dézipper à la racine du projet.")
n_kp = len(glob.glob("data/keypoints/*.npy"))
check(n_kp >= 3241, f"data/keypoints/*.npy ({n_kp} fichiers, attendu ≥ 3241)",
      "Points clés incomplets : dézipper signword_data.zip à la racine (nécessaire seulement pour les scripts 12, 13, 20).")

print("\n3. Contenu")
if os.path.exists("data/clean/classes.json"):
    check(json.load(open("data/clean/classes.json")) == CLASSES, f"classes.json = {CLASSES}")
if os.path.exists(BIG[0]):
    z = np.load(BIG[0])
    X, fold = z["X"], z["fold"]
    check(X.shape == (3241, 48, 49, 3), f"dataset_L48.npz : X {X.shape} (attendu (3241, 48, 49, 3))")
    check(int((fold >= 0).sum()) == 1947 and int((fold < 0).sum()) == 1294,
          f"{int((fold >= 0).sum())} vidéos de développement (attendu 1947), {int((fold < 0).sum())} de test (attendu 1294)")

print("\n4. Modèles")
try:
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from sw_model import load_ensemble, predict_proba
    if len(models) == 3 and os.path.exists(BIG[0]):
        ens = load_ensemble(models)
        j = np.where(fold >= 0)[0][:4]                     # quelques vidéos de DÉVELOPPEMENT seulement
        P = predict_proba(ens, X[j], z["hands"][j], z["valid"][j])
        check(P.shape == (4, 8) and np.allclose(P.sum(1), 1, atol=1e-4), "les 3 modèles se chargent et prédisent (4 vidéos de dev)")
    else:
        print("  (chargement des modèles ignoré : fichiers manquants)")
except ImportError as e:
    check(False, f"bibliothèque manquante ({e.name})", f"pip install -r requirements.txt  (manque : {e.name})")

print()
if problems:
    print("À CORRIGER :")
    for p in problems:
        print("  -", p)
    sys.exit(1)
print("Tout est prêt : vous pouvez continuer sans rien réentraîner (voir README, section 13).")
