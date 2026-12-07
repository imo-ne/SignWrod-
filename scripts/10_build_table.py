"""
Étape 2a : construire le tableau des vidéos pour la détection de signes d'urgence.

Classes : les signes listés dans config/emergency_signs.txt + la classe "other"
(les ~100 mots non urgents de data/subset.csv).

Les folds sont attribués PAR SIGNEUR, indépendamment des classes choisies, et sauvegardés
dans data/clean/signer_folds.csv : ajouter un signe plus tard ne change donc aucun fold.

Sorties (dans data/clean/) :
    emergency_table.csv   une ligne par vidéo : zip_path, word, label, class_id, signer, split, fold, keypoint_file
    classes.json          liste ordonnée des classes ("other" = 0)
    signer_folds.csv      signeur -> fold (réutilisé aux exécutions suivantes)
"""
import json
import os

import pandas as pd

SPL = "data/asl_raw/ASL_Citizen/splits"
CONF = "config/emergency_signs.txt"
SUBSET = "data/subset.csv"
OUT = "data/clean"
VIDEO_ROOT = "data/asl_raw"
N_FOLDS = 5

os.makedirs(OUT, exist_ok=True)

# ---------------------------------------------------------------- 1. liste des signes d'urgence
emergency = []
for line in open(CONF, encoding="utf-8"):
    line = line.strip()
    if line and not line.startswith("#"):
        emergency.append(line.upper())
print("signes d'urgence demandés :", emergency)

# ---------------------------------------------------------------- 2. tout ASL Citizen (métadonnées)
asl = pd.concat(
    [pd.read_csv(f"{SPL}/{s}.csv").assign(split=s) for s in ["train", "val", "test"]],
    ignore_index=True,
)
asl = asl.rename(columns={"Participant ID": "signer", "Video file": "video", "Gloss": "gloss"})
asl["gloss"] = asl["gloss"].astype(str).str.strip().str.upper()
asl["zip_path"] = asl["video"].apply(
    lambda v: v if str(v).startswith("ASL_Citizen") else f"ASL_Citizen/videos/{v}"
)

# ---------------------------------------------------------------- 3. vidéos d'urgence
emg = asl[asl["gloss"].isin(emergency)].copy()
missing = [g for g in emergency if g not in set(emg["gloss"])]
if missing:
    raise SystemExit(f"Glose(s) introuvable(s) dans ASL Citizen : {missing}")
emg["word"] = emg["gloss"].str.lower()
emg["label"] = emg["word"]

# ---------------------------------------------------------------- 4. classe "other"
sub = pd.read_csv(SUBSET)  # zip_path, word, signer, split
removed = sorted(set(sub["word"].str.upper()) & set(emergency))
oth = sub[~sub["word"].str.upper().isin(emergency)].copy()
oth["label"] = "other"
print("mots retirés de 'other' car devenus signes d'urgence :", removed)

cols = ["zip_path", "word", "label", "signer", "split"]
table = pd.concat([emg[cols], oth[cols]], ignore_index=True)
assert not table["zip_path"].duplicated().any(), "vidéo en double dans le tableau"

# ---------------------------------------------------------------- 5. classes
classes = ["other"] + sorted(g.lower() for g in emergency)
cid = {c: i for i, c in enumerate(classes)}
table["class_id"] = table["label"].map(cid)
json.dump(classes, open(f"{OUT}/classes.json", "w"), indent=1)

# ---------------------------------------------------------------- 6. folds par signeur (stables)
folds_path = f"{OUT}/signer_folds.csv"
fmap = {}
if os.path.exists(folds_path):
    old = pd.read_csv(folds_path)
    fmap = dict(zip(old["signer"], old["fold"]))
    print(f"folds existants réutilisés pour {len(fmap)} signeurs")

dev = asl[asl["split"].isin(["train", "val"])]
counts = dev.groupby("signer").size().rename("n").reset_index()
load = {k: 0 for k in range(N_FOLDS)}
for s, n in zip(counts["signer"], counts["n"]):
    if s in fmap:
        load[fmap[s]] += n
new = counts[~counts["signer"].isin(fmap)].sort_values(["n", "signer"], ascending=[False, True])
for s, n in zip(new["signer"], new["n"]):
    f = min(load, key=lambda k: (load[k], k))   # fold le moins chargé
    fmap[s] = f
    load[f] += n
pd.DataFrame(sorted(fmap.items()), columns=["signer", "fold"]).to_csv(folds_path, index=False)

table["fold"] = table.apply(lambda r: -1 if r["split"] == "test" else fmap.get(r["signer"]), axis=1)
assert table["fold"].notna().all(), "signeur sans fold"
table["fold"] = table["fold"].astype(int)
table["keypoint_file"] = table["zip_path"].apply(
    lambda p: os.path.splitext(os.path.basename(p))[0] + ".npy"
)
table.to_csv(f"{OUT}/emergency_table.csv", index=False)

# ---------------------------------------------------------------- 7. vérifications
pd.set_option("display.width", 200)
print("\n=== Vidéos par classe et par split ===")
print(table.pivot_table(index="label", columns="split", values="zip_path",
                        aggfunc="count", fill_value=0)[["train", "val", "test"]].assign(
    total=lambda d: d.sum(axis=1)))

print("\n=== Vidéos par classe et par fold (-1 = test) ===")
print(table.pivot_table(index="label", columns="fold", values="zip_path",
                        aggfunc="count", fill_value=0))

dev_t = table[table["fold"] >= 0]
sets = [set(dev_t[dev_t["fold"] == k]["signer"]) for k in range(N_FOLDS)]
overlap = sum(len(sets[i] & sets[j]) for i in range(N_FOLDS) for j in range(i + 1, N_FOLDS))
test_sig = set(table[table["fold"] == -1]["signer"])
print("\nsigneurs partagés entre deux folds :", overlap)
print("signeurs partagés entre développement et test :", len(set(dev_t["signer"]) & test_sig))
print("signeurs par fold :", [len(s) for s in sets], "| test :", len(test_sig))

n_emg = (table["label"] != "other").sum()
n_oth = (table["label"] == "other").sum()
print(f"\nurgence : {n_emg} vidéos | other : {n_oth} vidéos | rapport other/urgence : {n_oth / n_emg:.1f}")
for lab in classes[1:]:
    per_fold = dev_t[dev_t["label"] == lab].groupby("fold").size().reindex(range(N_FOLDS), fill_value=0)
    if (per_fold == 0).any():
        print(f"ATTENTION : '{lab}' absent d'au moins un fold : {per_fold.tolist()}")

on_disk = table["zip_path"].apply(lambda p: os.path.exists(os.path.join(VIDEO_ROOT, p)))
print(f"\nvidéos déjà sur le disque : {on_disk.sum()} / {len(table)}  (à télécharger : {(~on_disk).sum()})")
print("tableau enregistré dans", f"{OUT}/emergency_table.csv")
