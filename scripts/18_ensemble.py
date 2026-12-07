"""
Étape 5e : stabilité par graines + ensemble (moyenne des probabilités de 3 GRU).

    python scripts/18_ensemble.py

Lit oof_gru.npy (graine 0), oof_gru_s1.npy, oof_gru_s2.npy ; écrit oof_gru_ens.npy.
Décision = classe la plus probable. Seul le développement (folds 0-4) est utilisé, le test reste fermé.
"""
import json
import sys

import numpy as np

sys.path.insert(0, "scripts")
from sw_utils import argmax_report, threshold_report

CLASSES = json.load(open("data/clean/classes.json"))
other = CLASSES.index("other")
z = np.load("data/clean/dataset_L48.npz")
ev = z["fold"] >= 0
y = z["y"][ev]
files = ["data/clean/oof_gru.npy", "data/clean/oof_gru_s1.npy", "data/clean/oof_gru_s2.npy"]
Ps = [np.load(f)[ev] for f in files]


def summary(P):
    pred = P.argmax(1)
    e, o = y != other, y == other
    return (100 * (pred[e] == y[e]).mean(), 100 * (pred[o] != other).mean(),
            100 * (pred[e] == other).mean())

print("=== Chaque graine seule (classe la plus probable) ===")
print("graine | urgences reconnues | fausses alarmes | manquées")
rows = []
for i, P in enumerate(Ps):
    r = summary(P); rows.append(r)
    print(f"  {i}    |      {r[0]:5.1f} %      |     {r[1]:.2f} %     | {r[2]:.1f} %")
rows = np.array(rows)
print(f"min-max reconnues : {rows[:,0].min():.1f} - {rows[:,0].max():.1f} %"
      f" | fausses alarmes : {rows[:,1].min():.2f} - {rows[:,1].max():.2f} %")

E = np.mean(Ps, axis=0)
np.save("data/clean/oof_gru_ens.npy", np.mean([np.load(f) for f in files], axis=0))
r = summary(E)
print(f"\n=== Ensemble (moyenne des 3) ===\nurgences reconnues {r[0]:.1f} % | "
      f"fausses alarmes {r[1]:.2f} % | manquées {r[2]:.1f} %")
argmax_report(y, E, CLASSES)
threshold_report(y, E, CLASSES)
print("\nprobabilités : data/clean/oof_gru_ens.npy  (analyse : python scripts/17_error_analysis.py data/clean/oof_gru_ens.npy)")
