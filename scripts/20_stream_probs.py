"""
Étape 6a : simuler un flux continu et calculer les probabilités du modèle fenêtre par fenêtre.

Ce que fait le script, en clair :
  - pour chaque signeur du développement, il colle bout à bout toutes ses vidéos (dans le désordre) avec un
    petit blanc entre elles : cela donne un "flux" de plusieurs minutes où des signes d'urgence sont cachés
    au milieu de centaines de mots ordinaires ;
  - une fenêtre de 1,6 s glisse sur ce flux (un pas de 4 images) ; si aucune main n'est visible, on ne
    demande rien au modèle ;
  - pour un signeur du fold k, on utilise le modèle entraîné SANS le fold k (script 19 --holdout) : le modèle
    n'a jamais vu ce signeur. Le test reste fermé.

    python scripts/20_stream_probs.py

Sortie : data/clean/stream_probs.pkl (lu par le script 21).
"""
import glob
import json
import os
import pickle
import time

import numpy as np
import pandas as pd

from sw_model import load_ensemble, predict_proba
from sw_stream import FPS, build_stream, hand_interval, stream_windows

CLASSES = json.load(open("data/clean/classes.json"))
other = CLASSES.index("other")
z = np.load("data/clean/dataset_L48.npz")
d = pd.DataFrame({"kp": z["keypoint_file"], "y": z["y"], "fold": z["fold"],
                  "signer": z["signer"], "weak": z["weak"]})
words = pd.read_csv("data/clean/emergency_table.csv").set_index("keypoint_file")["word"].to_dict()
d = d[(d["fold"] >= 0) & ~d["weak"]]

models = {}
for k in range(5):
    paths = sorted(glob.glob(f"models/gru_fold{k}_s*.pt"))
    if not paths:
        raise SystemExit(f"modèles du fold {k} introuvables : lancez d'abord python scripts/19_train_final.py --holdout")
    models[k] = load_ensemble(paths)
print("modèles par fold :", {k: len(v) for k, v in models.items()})

out, t0 = [], time.time()
signers = sorted(d["signer"].unique())
for n, s in enumerate(signers):
    g = d[d["signer"] == s].sample(frac=1.0, random_state=n)
    k = int(g["fold"].iloc[0])
    arrays, labels, names = [], [], []
    for r in g.itertuples():
        a = np.load(os.path.join("data/keypoints", r.kp)).astype(np.float32)
        if a.ndim != 3 or a.shape[1:] != (75, 3) or hand_interval(a) is None:
            continue
        arrays.append(a); labels.append(int(r.y)); names.append(str(words.get(r.kp, '?')))
    stream, spans = build_stream(arrays)
    events, videos = [], []
    for a, (st, en), y, w in zip(arrays, spans, labels, names):
        f, l = hand_interval(a)
        videos.append({"word": w, "cls": y, "start": st, "end": en, "hand_start": st + f, "hand_end": st + l})
        if y != other:
            events.append({"cls": y, "start": st + f, "end": st + l})
    ends, ok, X, H, V = stream_windows(stream)
    P = np.zeros((0, len(CLASSES)), dtype=np.float32)
    if len(ok):
        P = np.concatenate([predict_proba(models[k], X[i:i + 256], H[i:i + 256], V[i:i + 256])
                            for i in range(0, len(ok), 256)])
    out.append({"signer": s, "fold": k, "frames": len(stream), "ends": ends, "ok": ok, "P": P, "events": events, "videos": videos})
    print(f"  {n + 1}/{len(signers)} signeur {s} (fold {k}) : {len(arrays)} vidéos, "
          f"{len(stream) / FPS / 60:.1f} min, {len(events)} urgences, {len(ok)}/{len(ends)} fenêtres évaluées "
          f"| {time.time() - t0:.0f}s")

pickle.dump({"classes": CLASSES, "fps": FPS, "streams": out}, open("data/clean/stream_probs.pkl", "wb"))
hours = sum(o["frames"] for o in out) / FPS / 3600
print(f"\nTotal : {len(out)} flux, {hours:.2f} h, {sum(len(o['events']) for o in out)} signes d'urgence cachés")
print("enregistré : data/clean/stream_probs.pkl")
