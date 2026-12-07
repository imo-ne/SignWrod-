"""
Étape 2b : télécharger seulement les vidéos du tableau qui ne sont pas encore sur le disque.

    python scripts/11_download_missing.py --limit 5     # test
    python scripts/11_download_missing.py               # tout

On peut l'arrêter (Ctrl+C) et le relancer : les fichiers déjà présents sont ignorés.
"""
import argparse
import os
import time

import pandas as pd
from remotezip import RemoteZip
from tqdm import tqdm

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
OUT = "data/asl_raw"
TABLE = "data/clean/emergency_table.csv"

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=None)
args = ap.parse_args()

df = pd.read_csv(TABLE)
todo = [p for p in df["zip_path"] if not os.path.exists(os.path.join(OUT, p))]
print(len(todo), "vidéos à télécharger")
if args.limit:
    todo = todo[: args.limit]
    print("--limit :", len(todo))

failed, t0 = [], time.time()
if todo:
    with RemoteZip(URL) as z:
        for p in tqdm(todo):
            try:
                z.extract(p, OUT)
            except Exception as e:
                failed.append(p)
                print("échec :", p, e)
print(f"terminé en {time.time() - t0:.0f}s, échecs : {len(failed)}")
missing = [p for p in df["zip_path"] if not os.path.exists(os.path.join(OUT, p))]
print("vidéos encore absentes du disque :", len(missing), "/", len(df))
