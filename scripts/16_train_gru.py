"""
Étape 5c : modèle temporel (GRU bidirectionnel) validé sur les 5 folds par signeur. Le TEST reste fermé.

Ce que fait le script, en clair :
  - chaque fenêtre (48 images x 49 points) devient une suite de vecteurs : positions + vitesses + présence des mains ;
  - le réseau lit la suite image par image (GRU), résume (moyenne + maximum dans le temps) et donne 8 probabilités ;
  - à chaque lot, on montre plus souvent les signes d'urgence (ils sont rares) et on déforme les exemples
    (vitesse, décalage de la fenêtre, miroir gauche/droite, rotation, bruit) pour compenser le peu de vidéos ;
  - les vidéos "weak" sont écartées de l'entraînement, gardées en validation ;
  - nombre d'époques FIXE (pas d'arrêt choisi sur la validation, pour ne pas la "voir").

Usage :
    python scripts/16_train_gru.py --smoke        # test rapide : 1 fold, 2 époques, petit échantillon
    python scripts/16_train_gru.py                # entraînement complet (5 folds)
    python scripts/16_train_gru.py --no-aug       # ablation : mêmes réglages, sans augmentations

Sorties : rapport à l'écran, data/clean/oof_gru.npy (probabilités de chaque vidéo de développement),
          data/clean/threshold_curve_gru.csv
"""
import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from sw_utils import argmax_report, augment, build_input, threshold_report

DATA = "data/clean/dataset_L48.npz"
CLASSES = json.load(open("data/clean/classes.json"))
N_FOLDS = 5

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true", help="test rapide")
ap.add_argument("--epochs", type=int, default=40)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--lr", type=float, default=2e-3)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--no-aug", action="store_true", help="ablation : entraîner sans augmentations")
args = ap.parse_args()

z = np.load(DATA)
X, hands, valid, y, fold, weak = z["X"], z["hands"], z["valid"], z["y"], z["fold"], z["weak"]
K = len(CLASSES)
other = CLASSES.index("other")
dev = fold >= 0
folds = [0] if args.smoke else list(range(N_FOLDS))
epochs = 2 if args.smoke else args.epochs
print(f"vidéos : {len(y)} | développement : {int(dev.sum())} | test (fermé) : {int((~dev).sum())}")
tag = ("_noaug" if args.no_aug else "") + (f"_s{args.seed}" if args.seed else "")
print(f"folds : {folds} | époques : {epochs} | lot : {args.batch} | augmentations : {'NON' if args.no_aug else 'oui'}")


class Net(nn.Module):
    def __init__(self, d_in, n_cls, hidden=96):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(d_in, 64), nn.ReLU(), nn.Dropout(0.2))
        self.gru = nn.GRU(64, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.3)
        self.out = nn.Linear(4 * hidden, n_cls)

    def forward(self, x, valid):
        o, _ = self.gru(self.proj(x))                       # (lot, images, 2*hidden)
        m = valid.unsqueeze(-1)                             # images réellement filmées
        mean = (o * m).sum(1) / m.sum(1).clamp(min=1.0)
        mx = o.masked_fill(m == 0, -1e4).max(1).values
        return self.out(self.drop(torch.cat([mean, mx], dim=1)))


def predict(model, idx, mu, sd):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), 256):
            j = idx[i:i + 256]
            xb = (build_input(X[j], hands[j]) - mu) / sd
            logits = model(torch.from_numpy(xb.astype(np.float32)),
                           torch.from_numpy(valid[j].astype(np.float32)))
            out.append(F.softmax(logits, dim=1).numpy())
    return np.concatenate(out)


P = np.zeros((len(y), K), dtype=np.float32)
for k in folds:
    t0 = time.time()
    rng = np.random.default_rng(args.seed + k)
    torch.manual_seed(args.seed + k)
    tr = np.where(dev & (fold != k) & ~weak)[0]
    va = np.where(dev & (fold == k))[0]
    if args.smoke:                                          # petit échantillon : toutes les urgences + 300 "other"
        e = tr[y[tr] != other]
        o = rng.choice(tr[y[tr] == other], size=300, replace=False)
        tr = np.concatenate([e, o])

    Ftr = build_input(X[tr], hands[tr])
    flat = Ftr.reshape(-1, Ftr.shape[-1])
    mu, sd = flat.mean(axis=0), flat.std(axis=0) + 1e-3     # standardisation calculée sur l'entraînement seulement
    model = Net(Ftr.shape[-1], K)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    cnt = np.bincount(y[tr], minlength=K)
    p_sample = 1.0 / np.sqrt(np.maximum(cnt, 1))[y[tr]]     # les classes rares sont tirées plus souvent
    p_sample /= p_sample.sum()
    steps = max(1, len(tr) // args.batch)

    for ep in range(epochs):
        model.train()
        total = 0.0
        for _ in range(steps):
            b = tr[rng.choice(len(tr), size=args.batch, p=p_sample)]
            xs, hs, vs = [], [], []
            for j in b:
                if args.no_aug:
                    a, h, v = X[j], hands[j], valid[j]
                else:
                    a, h, v = augment(X[j], hands[j], valid[j], rng)
                xs.append(a); hs.append(h); vs.append(v)
            xb = (build_input(np.stack(xs), np.stack(hs)) - mu) / sd
            logits = model(torch.from_numpy(xb.astype(np.float32)),
                           torch.from_numpy(np.stack(vs).astype(np.float32)))
            loss = F.cross_entropy(logits, torch.from_numpy(y[b].astype(np.int64)))
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            total += float(loss.item())
        sched.step()
        if ep == 0 or (ep + 1) % 10 == 0 or ep + 1 == epochs:
            print(f"  fold {k} époque {ep + 1:>3}/{epochs} | perte {total / steps:.3f} | "
                  f"{time.time() - t0:.0f}s écoulées")
    P[va] = predict(model, va, mu, sd)
    print(f"fold {k} terminé en {time.time() - t0:.0f}s (entraînement {len(tr)}, validation {len(va)})")

if args.smoke:
    print("\nTest rapide terminé : le script fonctionne. Lancez-le sans --smoke pour l'entraînement complet.")
else:
    ev = dev
    np.save(f"data/clean/oof_gru{tag}.npy", P)
    argmax_report(y[ev], P[ev], CLASSES)
    cv = threshold_report(y[ev], P[ev], CLASSES)
    cv.to_csv(f"data/clean/threshold_curve_gru{tag}.csv", index=False)
    print(f"\nprobabilités : data/clean/oof_gru{tag}.npy | courbe : data/clean/threshold_curve_gru{tag}.csv")
