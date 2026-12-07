"""
Étape 5a : baseline = descripteurs de trajectoire + SVM, validée sur les 5 folds par signeur.

Le TEST n'est pas utilisé ici (fold = -1) : il sera ouvert une seule fois, à la fin, pour le modèle choisi.
Les vidéos "weak" sont écartées de l'entraînement mais gardées en validation.

Sorties : rapport à l'écran + data/clean/oof_svm.csv (prédiction de chaque vidéo de développement).
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA = "data/clean/dataset_L48.npz"
CLASSES = json.load(open("data/clean/classes.json"))
N_SEG = 8          # la fenêtre est résumée en 8 tranches de temps
C = 10.0           # force de l'ajustement du SVM
N_FOLDS = 5

z = np.load(DATA)
X, hands, y, fold, weak = z["X"], z["hands"], z["y"], z["fold"], z["weak"]
files = z["keypoint_file"]
other = CLASSES.index("other")
emg_ids = [i for i in range(len(CLASSES)) if i != other]


def features(X, hands):
    """Moyenne des coordonnées par tranche de temps + part d'images avec une main par tranche."""
    n, L = X.shape[:2]
    seg = L // N_SEG
    pos = X[:, : seg * N_SEG].reshape(n, N_SEG, seg, -1).mean(axis=2).reshape(n, -1)
    pres = hands[:, : seg * N_SEG].astype(np.float32).reshape(n, N_SEG, seg, 2).mean(axis=2).reshape(n, -1)
    return np.concatenate([pos, pres], axis=1)


F = features(X, hands)
print("descripteurs :", F.shape, "(vidéos, valeurs par vidéo)")
dev = fold >= 0
print("vidéos de développement :", int(dev.sum()), "| test (non utilisé) :", int((~dev).sum()))

oof = np.full(len(y), -1)
f1_folds = []
t0 = time.time()
for k in range(N_FOLDS):
    tr = dev & (fold != k) & ~weak
    va = dev & (fold == k)
    model = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=C, gamma="scale", class_weight="balanced"))
    model.fit(F[tr], y[tr])
    oof[va] = model.predict(F[va])
    f1 = f1_score(y[va], oof[va], labels=emg_ids, average="macro", zero_division=0)
    f1_folds.append(f1)
    print(f"fold {k}: entraînement {int(tr.sum())} | validation {int(va.sum())} | "
          f"F1 moyen (signes d'urgence) {f1:.3f}")
print(f"temps : {time.time() - t0:.0f}s")
print(f"\nF1 moyen sur les 5 folds : {np.mean(f1_folds):.3f} +/- {np.std(f1_folds):.3f}")

yd, pd_ = y[dev], oof[dev]
names = CLASSES
pd.set_option("display.width", 200)
print("\n=== Matrice de confusion (lignes = vrai, colonnes = prédit), folds regroupés ===")
cm = confusion_matrix(yd, pd_, labels=range(len(names)))
print(pd.DataFrame(cm, index=names, columns=names).to_string())

p, r, f, s = precision_recall_fscore_support(yd, pd_, labels=range(len(names)), zero_division=0)
print("\n=== Par classe (folds regroupés) ===")
print(pd.DataFrame({"precision": p.round(3), "rappel": r.round(3), "f1": f.round(3), "videos": s},
                   index=names).to_string())

is_e = np.isin(yd, emg_ids)
detected = (pd_[is_e] == yd[is_e]).mean()
missed = (pd_[is_e] == other).mean()
confused = ((pd_[is_e] != other) & (pd_[is_e] != yd[is_e])).mean()
fa = np.isin(pd_[~is_e], emg_ids).mean()
print("\n=== Ce qui compte pour l'application ===")
print(f"signes d'urgence bien reconnus  : {detected:.1%}  ({int(is_e.sum())} vidéos)")
print(f"signes d'urgence pris pour 'other' (manqués) : {missed:.1%}")
print(f"signes d'urgence confondus avec un autre signe d'urgence : {confused:.1%}")
print(f"vidéos 'other' déclenchant une urgence (fausse alarme par vidéo) : {fa:.2%}  "
      f"({int(np.isin(pd_[~is_e], emg_ids).sum())} sur {int((~is_e).sum())})")
print(f"pour comparaison, toujours répondre 'other' : exactitude {(~is_e).mean():.1%}, "
      "mais 0 % des urgences détectées")

pd.DataFrame({"keypoint_file": files[dev], "true": [names[i] for i in yd],
              "pred": [names[i] for i in pd_]}).to_csv("data/clean/oof_svm.csv", index=False)
print("\nprédictions enregistrées : data/clean/oof_svm.csv")
