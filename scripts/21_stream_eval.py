"""
Étape 6b : choisir le seuil et la persistance, mesurer fausses alarmes PAR HEURE et délai de détection.

    python scripts/21_stream_eval.py                      # fausses alarmes max : 5 par heure
    python scripts/21_stream_eval.py --max-fa-hour 2

Règles de comptage (sur les flux simulés du script 20) :
  - un signe d'urgence caché dans le flux est DÉTECTÉ si une alerte de la bonne classe tombe entre le début de
    son geste et 1 s après sa fin ; CONFONDU si l'alerte est d'une autre classe ; MANQUÉ s'il n'y a aucune alerte ;
  - toute alerte hors de ces intervalles est une FAUSSE ALARME ;
  - délai = temps entre le début du geste et la première bonne alerte.
"""
import argparse
import pickle

import numpy as np
import pandas as pd

from sw_stream import AlertDetector, FPS, STRIDE

ap = argparse.ArgumentParser()
ap.add_argument("--max-fa-hour", type=float, default=5.0)
ap.add_argument("--thr", type=float, default=None, help="réglage à analyser (sinon le meilleur)")
ap.add_argument("--k", type=int, default=None)
args = ap.parse_args()

D = pickle.load(open("data/clean/stream_probs.pkl", "rb"))
CLASSES, fps = D["classes"], D["fps"]
EMG = [i for i, c in enumerate(CLASSES) if c != "other"]
GRACE = int(1.0 * fps)                                       # 1 s après la fin du geste
hours = sum(s["frames"] for s in D["streams"]) / fps / 3600


def run(thr, k, collect=None):
    det_n = conf_n = miss_n = fa_n = 0
    delays, per_class = [], {c: [0, 0] for c in EMG}
    for s in D["streams"]:
        dt = AlertDetector(EMG, thr=thr, k=k)
        row = {int(i): j for j, i in enumerate(s["ok"])}
        alerts = []
        for i, e in enumerate(s["ends"]):
            c = dt.update(s["P"][row[i]] if i in row else None)
            if c is not None:
                alerts.append((int(e), c))
        used = set()
        for ev in s["events"]:
            inside = [(j, e, c) for j, (e, c) in enumerate(alerts) if ev["start"] <= e <= ev["end"] + GRACE]
            used.update(j for j, _, _ in inside)
            good = [e for _, e, c in inside if c == ev["cls"]]
            per_class[ev["cls"]][1] += 1
            if good:
                det_n += 1; per_class[ev["cls"]][0] += 1
                delays.append((min(good) - ev["start"]) / fps)
            elif inside:
                conf_n += 1
            else:
                miss_n += 1
        fa_n += len(alerts) - len(used)
        if collect is not None:
            for j, (e, c) in enumerate(alerts):
                if j not in used:
                    collect.append((s, e, c))
    n = det_n + conf_n + miss_n
    return dict(thr=thr, k=k, detectees=100 * det_n / n, confondues=100 * conf_n / n, manquees=100 * miss_n / n,
                fa_heure=fa_n / hours, delai_med=float(np.median(delays)) if delays else np.nan,
                delai_p90=float(np.percentile(delays, 90)) if delays else np.nan, per_class=per_class, n=n)


rows = [run(t, k) for t in (0.5, 0.6, 0.7, 0.8, 0.9) for k in (1, 2, 3, 4)]
tab = pd.DataFrame(rows).drop(columns=["per_class"])
n_ev = rows[0]["n"]
print(f"flux simulés : {len(D['streams'])} signeurs, {hours:.2f} h, {n_ev} signes d'urgence cachés")
print(f"(fenêtre 1,6 s, un pas toutes les {STRIDE} images = {fps / STRIDE:.1f} prédictions/s ; "
      f"persistance k = nombre de fenêtres consécutives)\n")
pd.set_option("display.width", 200)
print(tab.round({"detectees": 1, "confondues": 1, "manquees": 1, "fa_heure": 1, "delai_med": 2, "delai_p90": 2})
      .rename(columns={"thr": "seuil", "k": "persist.", "detectees": "détectées %", "confondues": "confondues %",
                       "manquees": "manquées %", "fa_heure": "fausses alarmes/h",
                       "delai_med": "délai méd. (s)", "delai_p90": "délai p90 (s)"}).drop(columns=["n"]).to_string(index=False))

ok = [r for r in rows if r["fa_heure"] <= args.max_fa_hour]
if not ok:
    print(f"\nAucune combinaison ne tient sous {args.max_fa_hour} fausses alarmes par heure.")
else:
    b = max(ok, key=lambda r: (r["detectees"], -r["delai_med"]))
    print(f"\n=== Meilleur réglage avec <= {args.max_fa_hour:g} fausses alarmes/h : seuil {b['thr']}, persistance {b['k']} ===")
    print(f"détectées {b['detectees']:.1f} % | confondues {b['confondues']:.1f} % | manquées {b['manquees']:.1f} % | "
          f"{b['fa_heure']:.1f} fausses alarmes/h | délai médian {b['delai_med']:.2f} s (p90 {b['delai_p90']:.2f} s)")
    print("par signe :", ", ".join(f"{CLASSES[c]} {a}/{n}" for c, (a, n) in b["per_class"].items()))

sel = (args.thr, args.k) if args.thr and args.k else ((b["thr"], b["k"]) if ok else None)
fas = []
if sel:
    run(sel[0], sel[1], fas)
if fas:
    print(f"\n=== D'où viennent les {len(fas)} fausses alarmes (seuil {sel[0]}, persistance {sel[1]}) ? ===")
    rows_ = []
    for s, e, c in fas:
        ctr = e - 24                                           # centre de la fenêtre
        v = next((v for v in s["videos"] if v["start"] - 24 <= ctr <= v["end"]), None)
        if v is None:
            rows_.append(("?", "hors vidéo", CLASSES[c], s["signer"])); continue
        phase = "pendant le geste" if v["hand_start"] <= ctr <= v["hand_end"] else "repos / transition"
        rows_.append((v["word"], phase, CLASSES[c], s["signer"]))
    f = pd.DataFrame(rows_, columns=["mot", "moment", "alerte", "signeur"])
    print(f["moment"].value_counts().to_string())
    print("\nmots et alertes :\n" + f.groupby(["mot", "alerte"]).size().sort_values(ascending=False).head(15).to_string())
    print("\nsigneurs :", f["signeur"].value_counts().to_dict())
print("\nAttention : les flux sont faits de mots isolés collés ; ils contiennent beaucoup plus de signes que la vie réelle,"
      "\net aucun moment de conversation naturelle. Le vrai test continu est à l'étape 8.")
