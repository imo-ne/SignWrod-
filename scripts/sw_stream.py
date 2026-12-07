"""
Détection en continu (numpy seulement) : fenêtre glissante, porte "mains présentes", persistance, alerte.
Utilisé par les scripts 20 et 21 et, plus tard, par l'application webcam.
"""
import numpy as np

L = 48                                   # fenêtre : 48 images = 1,6 s à 30 images/s (comme à l'entraînement)
STRIDE = 4                               # une prédiction toutes les 4 images (7,5 par seconde)
FPS = 30.0
PAD = 24                                 # images vides entre deux vidéos d'un flux simulé
MIN_HAND = 8                             # il faut au moins 8 images avec une main dans la fenêtre
POSE_KEEP = [0, 11, 12, 13, 14, 15, 16]  # nez, épaules, coudes, poignets (comme le script 13)
N_POSE = len(POSE_KEEP)
LS, RS = 11, 12
CLIP = 4.0


def hand_frames(a):
    """(T,) booléen : au moins une main détectée dans l'image."""
    return (a[:, 33:75] != 0).any(axis=(1, 2))


def hand_interval(a):
    idx = np.where(hand_frames(a))[0]
    return (int(idx[0]), int(idx[-1])) if len(idx) else None


def normalize_window(a):
    """a : (L, 75, 3) points bruts MediaPipe -> (X (L,49,3), hands (L,2), valid (L,)) ou None.
    Même normalisation que le script 13, mais calculée sur la fenêtre elle-même."""
    pose, lh, rh = a[:, :33], a[:, 33:54], a[:, 54:75]
    pts = np.concatenate([pose[:, POSE_KEEP], lh, rh], axis=1)
    det = (pts != 0).any(axis=2)
    hand_l = det[:, N_POSE:N_POSE + 21].any(axis=1)
    hand_r = det[:, N_POSE + 21:].any(axis=1)
    ok = (pose[:, LS] != 0).any(axis=1) & (pose[:, RS] != 0).any(axis=1)
    if ok.sum() == 0:
        return None
    mid = (pose[ok, LS, :2] + pose[ok, RS, :2]) / 2
    scale = float(np.median(np.linalg.norm(pose[ok, LS, :2] - pose[ok, RS, :2], axis=1)))
    if scale < 1e-3:
        return None
    center = np.median(mid, axis=0)
    n = pts.copy()
    n[..., :2] = (pts[..., :2] - center) / scale
    n[..., 2] = pts[..., 2] / scale
    n[~det] = 0.0
    n = np.clip(n, -CLIP, CLIP).astype(np.float32)
    hands = np.stack([hand_l, hand_r], axis=1)
    return n, hands, np.ones(len(a), dtype=bool)


def build_stream(arrays, pad=PAD):
    """Colle des vidéos bout à bout avec des images vides entre elles. Retourne (flux, [(début, fin) de chaque vidéo])."""
    parts, spans, pos = [], [], 0
    gap = np.zeros((pad, 75, 3), dtype=np.float32)
    for a in arrays:
        parts += [gap, a]
        spans.append((pos + pad, pos + pad + len(a) - 1))
        pos += pad + len(a)
    parts.append(gap)
    return np.concatenate(parts), spans


def stream_windows(a, stride=STRIDE):
    """Fenêtres glissantes d'un flux (T,75,3).
    Retourne ends (images de fin de toutes les fenêtres), ok (index dans ends des fenêtres qui passent la porte),
    et X, hands, valid des fenêtres retenues."""
    T = len(a)
    ends = np.arange(L - 1, T, stride)
    cs = np.concatenate([[0], np.cumsum(hand_frames(a))])
    ok, Xs, Hs, Vs = [], [], [], []
    for i, e in enumerate(ends):
        if cs[e + 1] - cs[e + 1 - L] < MIN_HAND:
            continue
        r = normalize_window(a[e + 1 - L:e + 1])
        if r is None:
            continue
        ok.append(i); Xs.append(r[0]); Hs.append(r[1]); Vs.append(r[2])
    if not ok:
        return ends, np.array([], dtype=int), np.zeros((0, L, 49, 3), np.float32), np.zeros((0, L, 2), bool), np.zeros((0, L), bool)
    return ends, np.array(ok), np.stack(Xs), np.stack(Hs), np.stack(Vs)


class AlertDetector:
    """Transforme les probabilités fenêtre par fenêtre en alertes.
    Alerte pour la classe c si p[c] >= seuil pendant k fenêtres de suite (persistance).
    Après une alerte, silence de `refractory` fenêtres (un signe = une alerte).
    update(None) = pas de mains / pas de prédiction : les compteurs repartent à zéro."""

    def __init__(self, emergency_ids, thr=0.5, k=2, refractory=16):
        self.ids = list(emergency_ids)
        self.thr, self.k, self.refractory = thr, k, refractory
        self.count = {c: 0 for c in self.ids}
        self.cool = 0

    def update(self, p):
        if self.cool > 0:
            self.cool -= 1
        if p is None:
            self.count = {c: 0 for c in self.ids}
            return None
        best = max(self.ids, key=lambda c: p[c])
        for c in self.ids:
            self.count[c] = self.count[c] + 1 if (c == best and p[c] >= self.thr) else 0
        if self.cool == 0 and self.count[best] >= self.k:
            self.count = {c: 0 for c in self.ids}
            self.cool = self.refractory
            return best
        return None
