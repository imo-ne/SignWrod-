"""
Étape 4 : normaliser les points clés et construire les fenêtres d'entraînement.

Pour chaque vidéo :
  1. on garde le haut du corps (nez, épaules, coudes, poignets) + les deux mains = 49 points ;
  2. on recentre sur les épaules et on divise par la largeur d'épaules (position et taille du signeur
     n'influencent plus les coordonnées) ;
  3. les points non détectés restent à 0 et un masque "main présente" est conservé ;
  4. on découpe une fenêtre fixe de L images centrée sur l'activité des mains
     (coupée si la vidéo est plus longue, complétée par du vide si elle est plus courte).

Sortie : data/clean/dataset_L48.npz
    X (n, L, 49, 3)   hands (n, L, 2) [gauche, droite]   valid (n, L)
    y (classe), fold, split, signer, label, keypoint_file, weak, classes
"""
import os

import numpy as np
import pandas as pd

TABLE = "data/clean/emergency_table.csv"
KP_DIR = "data/keypoints"
CLASSES = "data/clean/classes.json"
L = 48                                   # longueur de la fenêtre (48 images = 1,6 s à 30 images/s)
OUT = f"data/clean/dataset_L{L}.npz"
POSE_KEEP = [0, 11, 12, 13, 14, 15, 16]  # nez, épaules, coudes, poignets
N_POSE = len(POSE_KEEP)
LS, RS = 11, 12                          # épaule gauche / droite (indices MediaPipe)
CLIP = 4.0                               # on borne les coordonnées normalisées à [-4, 4]
MIN_HAND_FRAMES = 8                      # sous ce seuil la vidéo est marquée "weak"


def process(a):
    pose, lh, rh = a[:, :33], a[:, 33:54], a[:, 54:75]
    pts = np.concatenate([pose[:, POSE_KEEP], lh, rh], axis=1)      # (T, 49, 3)
    det = (pts != 0).any(axis=2)                                     # (T, 49) point détecté ?
    hand_l = det[:, N_POSE:N_POSE + 21].any(axis=1)
    hand_r = det[:, N_POSE + 21:].any(axis=1)

    ok_sh = (pose[:, LS] != 0).any(axis=1) & (pose[:, RS] != 0).any(axis=1)
    if ok_sh.sum() == 0:
        return None
    mid = (pose[ok_sh, LS, :2] + pose[ok_sh, RS, :2]) / 2
    scale = float(np.median(np.linalg.norm(pose[ok_sh, LS, :2] - pose[ok_sh, RS, :2], axis=1)))
    if scale < 1e-3:
        return None
    center = np.median(mid, axis=0)

    n = pts.copy()
    n[..., :2] = (pts[..., :2] - center) / scale
    n[..., 2] = pts[..., 2] / scale
    n[~det] = 0.0                                                    # non détecté = 0 (pas recentré)
    n_clipped = int((np.abs(n[det]) > CLIP).sum())
    n = np.clip(n, -CLIP, CLIP)

    act = hand_l | hand_r
    T = len(a)
    if act.any():
        idx = np.where(act)[0]
        first, last = int(idx[0]), int(idx[-1])
        c = (first + last) // 2
        span = last - first + 1
    else:
        c, span = T // 2, 0
    ids = np.arange(c - L // 2, c - L // 2 + L)
    valid = (ids >= 0) & (ids < T)

    X = np.zeros((L, pts.shape[1], 3), dtype=np.float32)
    hands = np.zeros((L, 2), dtype=bool)
    X[valid] = n[ids[valid]]
    hands[valid, 0] = hand_l[ids[valid]]
    hands[valid, 1] = hand_r[ids[valid]]
    stats = dict(scale=scale, span=span, hand_frames=int(act.sum()),
                 n_clipped=n_clipped, n_det=int(det.sum()))
    return X, hands, valid, stats


df = pd.read_csv(TABLE)
Xs, Hs, Vs, keep, S = [], [], [], [], []
failed = []
for r in df.itertuples():
    path = os.path.join(KP_DIR, r.keypoint_file)
    a = np.load(path).astype(np.float32)
    res = process(a) if a.ndim == 3 and a.shape[1:] == (75, 3) else None
    if res is None:
        failed.append(r.keypoint_file)
        continue
    X, h, v, st = res
    Xs.append(X); Hs.append(h); Vs.append(v); S.append(st); keep.append(r.Index)

d = df.loc[keep].reset_index(drop=True)
st = pd.DataFrame(S)
weak = (st["hand_frames"] < MIN_HAND_FRAMES).to_numpy()
np.savez_compressed(
    OUT,
    X=np.stack(Xs), hands=np.stack(Hs), valid=np.stack(Vs),
    y=d["class_id"].to_numpy(), fold=d["fold"].to_numpy(),
    split=d["split"].to_numpy().astype(str), signer=d["signer"].to_numpy().astype(str),
    label=d["label"].to_numpy().astype(str), keypoint_file=d["keypoint_file"].to_numpy().astype(str),
    weak=weak,
)

pd.set_option("display.width", 200)
print("fenêtres construites :", len(d), "/", len(df), "| écartées (forme invalide ou pas d'épaules) :", len(failed))
if failed:
    print("   ", failed[:5])
print("forme X :", np.stack(Xs).shape, "-> (vidéos, images, points, coordonnées)")
print("\nlargeur d'épaules en pixels normalisés (échelle utilisée) :")
print(st["scale"].describe().round(3).to_string())
print(f"\nvaleurs bornées à ±{CLIP} : {st['n_clipped'].sum()} sur {st['n_det'].sum() * 3} "
      f"({st['n_clipped'].sum() / (st['n_det'].sum() * 3):.4%})")
act = st[st["span"] > 0]["span"]
print(f"\ndurée de l'activité des mains (images) : médiane {act.median():.0f}, "
      f"90e centile {act.quantile(.9):.0f}, max {act.max():.0f}")
print(f"signes qui tiennent entièrement dans la fenêtre de {L} images : {(act <= L).mean():.1%}")
print("vidéos 'weak' (< %d images avec une main) :" % MIN_HAND_FRAMES, int(weak.sum()))
print("\nvidéos par classe et par split (weak entre parenthèses) :")
t = d.assign(weak=weak).groupby(["label", "split"]).agg(n=("weak", "size"), w=("weak", "sum")).reset_index()
t["txt"] = t["n"].astype(str) + " (" + t["w"].astype(str) + ")"
print(t.pivot(index="label", columns="split", values="txt")[["train", "val", "test"]].to_string())
print("\nfichier :", OUT, f"({os.path.getsize(OUT) / 1e6:.0f} Mo)")
