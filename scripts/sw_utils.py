"""
Fonctions communes (numpy seulement) : augmentations, entrées du réseau, rapports d'évaluation.
Ce fichier doit rester dans le même dossier que 16_train_gru.py.
"""
import numpy as np
import pandas as pd

# Ordre des 49 points : 0 nez | 1,2 épaules G/D | 3,4 coudes G/D | 5,6 poignets G/D | 7-27 main G | 28-48 main D
POSE_SWAP = [(1, 2), (3, 4), (5, 6)]


def det_mask(X):
    """Point détecté = pas exactement (0, 0, 0)."""
    return (X != 0).any(axis=-1)


# ---------------------------------------------------------------- augmentations (un échantillon)
def mirror(X, hands):
    """Miroir gauche/droite : x -> -x, on échange gauche et droite (épaules, coudes, poignets, mains)."""
    X = X.copy()
    X[..., 0] = -X[..., 0]
    idx = np.arange(49)
    for a, b in POSE_SWAP:
        idx[a], idx[b] = b, a
    idx[7:28], idx[28:49] = np.arange(28, 49), np.arange(7, 28)
    return X[:, idx], hands[:, ::-1].copy()


def _shift(X, hands, valid, s):
    Xn, hn, vn = np.zeros_like(X), np.zeros_like(hands), np.zeros_like(valid)
    if s == 0:
        return X.copy(), hands.copy(), valid.copy()
    if s > 0:
        Xn[s:], hn[s:], vn[s:] = X[:-s], hands[:-s], valid[:-s]
    else:
        Xn[:s], hn[:s], vn[:s] = X[-s:], hands[-s:], valid[-s:]
    return Xn, hn, vn


def augment(X, hands, valid, rng):
    """Vitesse, décalage de la fenêtre, miroir, rotation / échelle, bruit. Les points absents restent à 0."""
    L = X.shape[0]
    f = rng.uniform(0.8, 1.25)                                   # vitesse du geste
    c = (L - 1) / 2
    src = np.rint(c + (np.arange(L) - c) / f).astype(int)
    ok = (src >= 0) & (src < L)
    sc_ = np.clip(src, 0, L - 1)
    X2 = np.where(ok[:, None, None], X[sc_], 0).astype(np.float32)
    h2 = np.where(ok[:, None], hands[sc_], False)
    v2 = ok & valid[sc_]
    X2, h2, v2 = _shift(X2, h2, v2, int(rng.integers(-12, 13)))  # le signe n'est pas toujours au centre
    if rng.random() < 0.5:                                       # signeurs gauchers
        X2, h2 = mirror(X2, h2)
    ang = np.deg2rad(rng.uniform(-10, 10))
    s = rng.uniform(0.9, 1.1)
    cs, sn = np.cos(ang), np.sin(ang)
    x, y = X2[..., 0].copy(), X2[..., 1].copy()
    X2[..., 0], X2[..., 1], X2[..., 2] = s * (cs * x - sn * y), s * (sn * x + cs * y), s * X2[..., 2]
    det = det_mask(X2)
    X2 = X2 + (rng.normal(0, 0.02, X2.shape) * det[..., None]).astype(np.float32)
    return X2.astype(np.float32), h2, v2


# ---------------------------------------------------------------- entrées du réseau (un lot)
def build_input(X, hands):
    """(n, L, 49, 3) -> (n, L, 296) : positions (147) + vitesses (147) + présence des mains (2).
    La vitesse n'est calculée que si le point est détecté dans deux images de suite."""
    n, L = X.shape[:2]
    pos = X.reshape(n, L, -1)
    det = det_mask(X)
    vel = np.zeros_like(X)
    pair = det[:, 1:] & det[:, :-1]
    vel[:, 1:] = (X[:, 1:] - X[:, :-1]) * pair[..., None]
    return np.concatenate([pos, vel.reshape(n, L, -1), hands.astype(np.float32)], axis=2).astype(np.float32)


# ---------------------------------------------------------------- rapports d'évaluation
def argmax_report(y, P, classes):
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
    other = classes.index("other")
    emg = [i for i in range(len(classes)) if i != other]
    pred = P.argmax(axis=1)
    pd.set_option("display.width", 200)
    print("\n=== Matrice de confusion (lignes = vrai, colonnes = prédit) ===")
    print(pd.DataFrame(confusion_matrix(y, pred, labels=range(len(classes))),
                       index=classes, columns=classes).to_string())
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(classes)), zero_division=0)
    print("\n=== Par classe ===")
    print(pd.DataFrame({"precision": p.round(3), "rappel": r.round(3), "f1": f.round(3), "videos": s},
                       index=classes).to_string())
    is_e = np.isin(y, emg)
    print("\n=== Ce qui compte pour l'application (décision = classe la plus probable) ===")
    print(f"signes d'urgence bien reconnus : {(pred[is_e] == y[is_e]).mean():.1%}  ({int(is_e.sum())} vidéos)")
    print(f"pris pour 'other' (manqués)    : {(pred[is_e] == other).mean():.1%}")
    print(f"confondus avec un autre signe d'urgence : "
          f"{((pred[is_e] != other) & (pred[is_e] != y[is_e])).mean():.1%}")
    n_fa = int(np.isin(pred[~is_e], emg).sum())
    print(f"fausses alarmes par vidéo 'other' : {n_fa / (~is_e).sum():.2%}  ({n_fa} sur {int((~is_e).sum())})")


def threshold_curve(y, P, classes):
    other = classes.index("other")
    emg = np.array([i for i in range(len(classes)) if i != other])
    best = emg[P[:, emg].argmax(axis=1)]
    conf = P[:, emg].max(axis=1)
    is_e = np.isin(y, emg)
    rows = []
    for t in np.linspace(0.01, 0.99, 99):
        fire = conf >= t
        rows.append({"seuil": round(t, 2), "fausses_alarmes": fire[~is_e].mean(),
                     "reconnues": (fire & (best == y))[is_e].mean(),
                     "confondues": (fire & (best != y))[is_e].mean(),
                     "manquees": (~fire)[is_e].mean()})
    return pd.DataFrame(rows)


def threshold_report(y, P, classes, fa_targets=(0.05, 0.02, 0.01, 0.005)):
    cv = threshold_curve(y, P, classes)
    print("\n=== Urgences bien reconnues pour un taux de fausses alarmes donné (par vidéo 'other') ===")
    row = {}
    for fa in fa_targets:
        ok = cv[cv["fausses_alarmes"] <= fa]
        row[f"FA<={fa:.1%}"] = f"{ok['reconnues'].max():.1%}" if len(ok) else "-"
    print(pd.DataFrame([row]).to_string(index=False))
    show = cv[cv["seuil"].isin([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])].copy()
    for c in ["fausses_alarmes", "reconnues", "confondues", "manquees"]:
        show[c] = (show[c] * 100).round(1).astype(str) + " %"
    print(show.to_string(index=False))
    return cv
