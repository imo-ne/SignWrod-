"""
Étape 5f : entraînement des modèles FINAUX (3 graines) sur tout le développement (folds 0-4, sans les 'weak').
Option --holdout (étape 6) : 5 modèles "sans le fold k", pour simuler un flux continu sur des signeurs jamais vus.

Pourquoi : jusqu'ici chaque modèle n'avait vu que 4 folds sur 5 (le 5e servait à le juger). Pour le modèle
livré, on utilise tous les signeurs du développement. Les réglages sont ceux déjà validés : on ne les change plus.
Le TEST reste fermé : ce script ne le lit pas.

    python scripts/19_train_final.py --smoke    # test rapide (1 modèle, 2 époques)
    python scripts/19_train_final.py            # 3 modèles, environ 5 à 8 minutes chacun
    python scripts/19_train_final.py --holdout  # 5 modèles (un par fold laissé de côté), graine 0, ~15 min

Sorties : models/gru_final_s0.pt, _s1.pt, _s2.pt (poids + normalisation + noms de classes)
          --holdout : models/gru_fold{k}_s{graine}.pt
"""
import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from sw_model import Net
from sw_utils import augment, build_input

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--holdout", action="store_true", help="un modèle par fold laissé de côté (pour l'étape 6)")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--seeds", type=int, nargs="+", default=None)
args = ap.parse_args()

CLASSES = json.load(open("data/clean/classes.json"))
K = len(CLASSES)
other = CLASSES.index("other")
z = np.load("data/clean/dataset_L48.npz")
X, hands, valid, y, fold, weak = z["X"], z["hands"], z["valid"], z["y"], z["fold"], z["weak"]
epochs = 2 if args.smoke else args.epochs
seeds = args.seeds or ([0] if args.holdout else [0, 1, 2])
if args.smoke:
    seeds = seeds[:1]
os.makedirs("models", exist_ok=True)


def train_one(tr, seed, path):
    t0 = time.time()
    if args.smoke:
        rng0 = np.random.default_rng(0)
        e = tr[y[tr] != other]
        tr = np.concatenate([e, rng0.choice(tr[y[tr] == other], size=300, replace=False)])
    Ftr = build_input(X[tr], hands[tr])
    flat = Ftr.reshape(-1, Ftr.shape[-1])
    mu, sd = flat.mean(axis=0), flat.std(axis=0) + 1e-3
    cnt = np.bincount(y[tr], minlength=K)
    p_sample = 1.0 / np.sqrt(np.maximum(cnt, 1))[y[tr]]
    p_sample /= p_sample.sum()
    steps = max(1, len(tr) // args.batch)
    rng = np.random.default_rng(1000 + seed)
    torch.manual_seed(1000 + seed)
    model = Net(Ftr.shape[-1], K)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    for ep in range(epochs):
        model.train()
        total = 0.0
        for _ in range(steps):
            b = tr[rng.choice(len(tr), size=args.batch, p=p_sample)]
            xs, hs, vs = [], [], []
            for j in b:
                a, h, v = augment(X[j], hands[j], valid[j], rng)
                xs.append(a); hs.append(h); vs.append(v)
            xb = (build_input(np.stack(xs), np.stack(hs)) - mu) / sd
            logits = model(torch.from_numpy(xb.astype(np.float32)),
                           torch.from_numpy(np.stack(vs).astype(np.float32)))
            loss = F.cross_entropy(logits, torch.from_numpy(y[b].astype(np.int64)))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        sched.step()
        if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == epochs:
            print(f"  {os.path.basename(path)} époque {ep + 1:>3}/{epochs} | perte {total / steps:.3f} | {time.time() - t0:.0f}s")
    torch.save({"state": model.state_dict(), "mu": mu, "sd": sd, "d_in": Ftr.shape[-1],
                "classes": CLASSES}, path)
    print(f"modèle enregistré : {path} ({time.time() - t0:.0f}s)")


dev = fold >= 0
if args.holdout:
    ks = [0] if args.smoke else range(5)
    print(f"modèles 'sans le fold k' | graines {seeds} | époques {epochs}")
    for k in ks:
        tr = np.where(dev & (fold != k) & ~weak)[0]
        for seed in seeds:
            train_one(tr, seed, f"models/gru_fold{k}_s{seed}.pt")
else:
    tr = np.where(dev & ~weak)[0]
    print(f"entraînement final : {len(tr)} vidéos de développement | graines {seeds} | époques {epochs}")
    for seed in seeds:
        train_one(tr, seed, f"models/gru_final_s{seed}.pt")
print("\nTerminé. Le test n'a pas été utilisé.")
