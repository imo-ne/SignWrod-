"""
Étape 5b : le compromis détection / fausses alarmes de la baseline.

Au lieu de laisser le SVM trancher (il répond "other" dès qu'il hésite), on lui demande une
probabilité par classe et on déclenche une alerte si la meilleure classe d'urgence dépasse un seuil t.
  - t bas  : on détecte plus d'urgences, mais on déclenche plus de fausses alarmes ;
  - t haut : l'inverse.

On compare aussi trois valeurs de C. Tout se fait sur les 5 folds par signeur (le test reste fermé).
Les fausses alarmes sont comptées PAR VIDÉO "other" : ce n'est pas encore un taux par heure.

Sorties : tableau à l'écran, data/clean/threshold_curve.csv, reports/baseline_threshold.png
"""
import json
import os
import time

import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA = "data/clean/dataset_L48.npz"
CLASSES = json.load(open("data/clean/classes.json"))
N_SEG, N_FOLDS = 8, 5
C_GRID = [1.0, 10.0, 100.0]
FA_TARGETS = [0.05, 0.02, 0.01, 0.005]     # taux de fausses alarmes par vidéo "other" visés
os.makedirs("reports", exist_ok=True)

z = np.load(DATA)
X, hands, y, fold, weak = z["X"], z["hands"], z["y"], z["fold"], z["weak"]
other = CLASSES.index("other")
emg_ids = np.array([i for i in range(len(CLASSES)) if i != other])


def features(X, hands):
    n, L = X.shape[:2]
    seg = L // N_SEG
    pos = X[:, : seg * N_SEG].reshape(n, N_SEG, seg, -1).mean(axis=2).reshape(n, -1)
    pres = hands[:, : seg * N_SEG].astype(np.float32).reshape(n, N_SEG, seg, 2).mean(axis=2).reshape(n, -1)
    return np.concatenate([pos, pres], axis=1)


F = features(X, hands)
dev = fold >= 0


def oof_probabilities(C):
    P = np.zeros((len(y), len(CLASSES)))
    for k in range(N_FOLDS):
        tr = dev & (fold != k) & ~weak
        va = dev & (fold == k)
        svc = SVC(kernel="rbf", C=C, gamma="scale", class_weight="balanced")
        # CalibratedClassifierCV transforme les scores du SVM en probabilités (3 sous-découpages internes)
        m = make_pipeline(StandardScaler(),
                          CalibratedClassifierCV(svc, method="sigmoid", cv=3, ensemble=False))
        m.fit(F[tr], y[tr])
        P[np.ix_(va, m.classes_)] = m.predict_proba(F[va])
    return P


def curve(P):
    """Pour chaque seuil t : part d'urgences bien reconnues / manquées / confondues, et fausses alarmes."""
    d = dev
    yd, Pd = y[d], P[d]
    best = emg_ids[Pd[:, emg_ids].argmax(axis=1)]           # meilleure classe d'urgence
    conf = Pd[:, emg_ids].max(axis=1)                        # sa probabilité
    is_e = np.isin(yd, emg_ids)
    rows = []
    for t in np.linspace(0.01, 0.99, 99):
        fire = conf >= t
        rows.append({
            "seuil": round(t, 2),
            "fausses_alarmes": fire[~is_e].mean(),
            "reconnues": (fire & (best == yd))[is_e].mean(),
            "confondues": (fire & (best != yd))[is_e].mean(),
            "manquees": (~fire)[is_e].mean(),
        })
    return pd.DataFrame(rows)


results = {}
for C in C_GRID:
    t0 = time.time()
    P = oof_probabilities(C)
    cv = curve(P)
    results[C] = (P, cv)
    print(f"C = {C:<6} ({time.time() - t0:.0f}s)")

pd.set_option("display.width", 200)
print("\n=== Urgences bien reconnues quand on accepte un taux de fausses alarmes donné ===")
print("(fausses alarmes = part des vidéos 'other' qui déclenchent une alerte)")
summary = []
for C, (P, cv) in results.items():
    row = {"C": C}
    for fa in FA_TARGETS:
        ok = cv[cv["fausses_alarmes"] <= fa]
        row[f"FA<={fa:.1%}"] = f"{ok['reconnues'].max():.1%}" if len(ok) else "-"
    summary.append(row)
print(pd.DataFrame(summary).to_string(index=False))

# C retenu : celui qui reconnaît le plus d'urgences à 1 % de fausses alarmes
def score(C):
    ok = results[C][1][results[C][1]["fausses_alarmes"] <= 0.01]
    return ok["reconnues"].max() if len(ok) else 0.0

bestC = max(C_GRID, key=score)
print(f"\nC retenu (meilleur à 1 % de fausses alarmes, choisi sur les folds de validation) : {bestC}")
cv = results[bestC][1]
cv.to_csv("data/clean/threshold_curve.csv", index=False)

print("\n=== Courbe détaillée pour C =", bestC, "===")
show = cv[cv["seuil"].isin([0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])].copy()
for c in ["fausses_alarmes", "reconnues", "confondues", "manquees"]:
    show[c] = (show[c] * 100).round(1).astype(str) + " %"
print(show.to_string(index=False))

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4.2))
    for C, (_, c) in results.items():
        ax.plot(c["fausses_alarmes"] * 100, c["reconnues"] * 100, label=f"C = {C:g}")
    ax.set_xlim(0, 10)
    ax.set_xlabel("fausses alarmes (% des vidéos 'other')")
    ax.set_ylabel("urgences bien reconnues (%)")
    ax.set_title("Baseline SVM : détection vs fausses alarmes (validation)")
    ax.grid(alpha=.3); ax.legend()
    fig.tight_layout(); fig.savefig("reports/baseline_threshold.png", dpi=130)
    print("\nfigure : reports/baseline_threshold.png")
except Exception as e:
    print("figure non créée :", e)
print("courbe : data/clean/threshold_curve.csv")
