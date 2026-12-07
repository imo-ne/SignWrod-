"""
Étape 3b : contrôle qualité des points clés.

Lit data/clean/emergency_table.csv et data/keypoints/*.npy et répond à :
  - les fichiers ont-ils la bonne forme, sans valeurs absurdes ?
  - dans combien d'images voit-on une main, et pendant combien de temps de suite ?
  - les vidéos "difficiles" sont-elles concentrées sur une classe, un signeur ou un split ?

Sortie : un rapport à l'écran + data/clean/keypoints_quality.csv (une ligne par vidéo).
"""
import os

import numpy as np
import pandas as pd

TABLE = "data/clean/emergency_table.csv"
KP_DIR = "data/keypoints"
OUT = "data/clean/keypoints_quality.csv"
MIN_HAND_FRAMES = 8        # < 8 images avec une main (~0,27 s) : signe probablement inexploitable
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 30)


def longest_run(mask):
    best = cur = 0
    for v in mask:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


df = pd.read_csv(TABLE)
rows, bad_shape, nan_files = [], [], []
xs_min, xs_max = [], []
for r in df.itertuples():
    path = os.path.join(KP_DIR, r.keypoint_file)
    if not os.path.exists(path):
        rows.append({"keypoint_file": r.keypoint_file, "missing": True})
        continue
    a = np.load(path)
    if a.ndim != 3 or a.shape[1:] != (75, 3):
        bad_shape.append((r.keypoint_file, a.shape))
        continue
    a = a.astype(np.float32)
    if np.isnan(a).any():
        nan_files.append(r.keypoint_file)
    left = (a[:, 33:54] != 0).any(axis=(1, 2))
    right = (a[:, 54:75] != 0).any(axis=(1, 2))
    anyh = left | right
    det = a[:, :, :2][a[:, :, :2].any(axis=2)]          # x, y des points détectés
    if len(det):
        xs_min.append(det.min()); xs_max.append(det.max())
    rows.append({
        "keypoint_file": r.keypoint_file, "missing": False, "T": len(a),
        "hand_frames": int(anyh.sum()), "longest_run": longest_run(anyh),
        "left_frac": float(left.mean()), "right_frac": float(right.mean()),
        "both_frac": float((left & right).mean()),
        "pose_frac": float((a[:, :33] != 0).any(axis=(1, 2)).mean()),
    })

q = pd.DataFrame(rows).merge(df, on="keypoint_file", how="left")
q.to_csv(OUT, index=False)
ok = q[~q["missing"]].copy()

print("=" * 70, "\n1. FICHIERS\n" + "=" * 70)
print("fichiers lus :", len(ok), "/", len(df), "| manquants :", int(q["missing"].sum()))
print("forme incorrecte :", len(bad_shape), bad_shape[:3])
print("fichiers avec NaN :", len(nan_files))
print(f"coordonnées x,y des points détectés : min {min(xs_min):.2f}, max {max(xs_max):.2f} "
      "(attendu : proche de 0 à 1)")
print("images avec la pose du corps détectée (moyenne) :", f"{ok['pose_frac'].mean():.1%}")

print("\n" + "=" * 70, "\n2. DURÉE DES VIDÉOS (images)\n" + "=" * 70)
print(ok["T"].describe().round(1).to_string())
print("vidéos de moins de 20 images :", int((ok["T"] < 20).sum()))

print("\n" + "=" * 70, "\n3. MAINS DÉTECTÉES\n" + "=" * 70)
print("images avec au moins une main (par vidéo) :")
print(ok["hand_frames"].describe().round(1).to_string())
print("plus longue suite d'images avec une main :")
print(ok["longest_run"].describe().round(1).to_string())
low = ok["hand_frames"] < MIN_HAND_FRAMES
print(f"\nvidéos avec moins de {MIN_HAND_FRAMES} images avec une main : {int(low.sum())} "
      f"({low.mean():.1%})")
print("vidéos sans aucune main :", int((ok["hand_frames"] == 0).sum()))
print("part des images avec 2 mains (médiane) :", f"{ok['both_frac'].median():.0%}")

print("\n" + "=" * 70, "\n4. OÙ SONT LES VIDÉOS DIFFICILES ?\n" + "=" * 70)
ok["low"] = low
g = ok.groupby("label").agg(videos=("low", "size"), faibles=("low", "sum"),
                            part=("low", "mean"), mediane_images_main=("hand_frames", "median"),
                            mediane_suite=("longest_run", "median"))
g["part"] = (g["part"] * 100).round(1)
print(g.to_string())
s = ok.groupby("split")["low"].agg(["size", "sum", "mean"])
s["mean"] = (s["mean"] * 100).round(1)
print("\npar split :\n", s.to_string())
sg = ok.groupby("signer")["low"].agg(["size", "sum", "mean"])
sg["mean"] = (sg["mean"] * 100).round(1)
print("\nsigneurs avec la plus forte part de vidéos faibles (au moins 20 vidéos) :")
print(sg[sg["size"] >= 20].sort_values("mean", ascending=False).head(8).to_string())

print("\n" + "=" * 70, "\n5. LES 12 VIDÉOS D'URGENCE LES PLUS FAIBLES\n" + "=" * 70)
emg = ok[ok["label"] != "other"].sort_values("hand_frames").head(12)
print(emg[["keypoint_file", "label", "signer", "split", "T", "hand_frames", "longest_run"]]
      .to_string(index=False))
print("\nrapport détaillé par vidéo :", OUT)
