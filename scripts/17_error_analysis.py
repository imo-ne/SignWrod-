"""
Étape 5d : analyse des erreurs d'un modèle (par défaut le GRU).

    python scripts/17_error_analysis.py                          # lit data/clean/oof_gru.npy
    python scripts/17_error_analysis.py data/clean/oof_gru_noaug.npy

Répond à : quels mots 'other' déclenchent de fausses alarmes, et vers quel signe d'urgence ?
           les résultats sont-ils stables d'un fold à l'autre ?
Décision prise ici = classe la plus probable (comme dans le rapport du script 16).
"""
import json
import sys

import numpy as np
import pandas as pd

OOF = sys.argv[1] if len(sys.argv) > 1 else "data/clean/oof_gru.npy"
CLASSES = json.load(open("data/clean/classes.json"))
other = CLASSES.index("other")
emg = [i for i in range(len(CLASSES)) if i != other]

z = np.load("data/clean/dataset_L48.npz")
P = np.load(OOF)
tab = pd.read_csv("data/clean/emergency_table.csv").set_index("keypoint_file")
d = tab.loc[z["keypoint_file"], ["word", "signer"]].reset_index()
d["fold"], d["y"], d["weak"] = z["fold"], z["y"], z["weak"]
d["pred"] = P.argmax(axis=1)
d["pred_name"] = [CLASSES[i] for i in d["pred"]]
d = d[d["fold"] >= 0]
pd.set_option("display.width", 200)
print("modèle :", OOF, "| vidéos de développement :", len(d))

is_e = d["y"].isin(emg)
print("\n=== Stabilité d'un fold à l'autre (signes d'urgence bien reconnus) ===")
rows = []
for k in sorted(d["fold"].unique()):
    f = d[d["fold"] == k]
    fe, fo = f[f["y"].isin(emg)], f[~f["y"].isin(emg)]
    rows.append({"fold": k, "urgences": len(fe), "reconnues": f"{(fe['pred'] == fe['y']).mean():.1%}",
                 "fausses alarmes": f"{fo['pred'].isin(emg).mean():.2%}", "signeurs": f["signer"].nunique()})
print(pd.DataFrame(rows).to_string(index=False))

fa = d[(~is_e) & d["pred"].isin(emg)]
print(f"\n=== Fausses alarmes : {len(fa)} vidéos 'other' déclenchent une urgence ===")
if len(fa):
    g = fa.groupby(["word", "pred_name"]).size().reset_index(name="videos").sort_values("videos", ascending=False)
    print(g.head(15).to_string(index=False))
    print("\npar signeur :", fa["signer"].value_counts().head(5).to_dict())
    print("vidéos 'weak' parmi elles :", int(fa["weak"].sum()))

mi = d[is_e & (d["pred"] != d["y"])]
print(f"\n=== Urgences non reconnues : {len(mi)} sur {int(is_e.sum())} ===")
mi = mi.assign(vrai=[CLASSES[i] for i in mi["y"]])
print(mi.groupby(["vrai", "pred_name"]).size().reset_index(name="videos").to_string(index=False))
print("par signeur :", mi["signer"].value_counts().head(5).to_dict())
