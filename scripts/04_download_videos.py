import os
import time
import pandas as pd
from remotezip import RemoteZip
from tqdm import tqdm

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
OUT = "data/asl_raw"
TEST_LIMIT = None

df = pd.read_csv("data/subset.csv")
todo = [p for p in df["zip_path"] if not os.path.exists(os.path.join(OUT, p))]
if TEST_LIMIT:
    todo = todo[:TEST_LIMIT]
print(len(todo), "videos to download")

failed = []
t0 = time.time()
with RemoteZip(URL) as z:
    for p in tqdm(todo):
        try:
            z.extract(p, OUT)
        except Exception as e:
            failed.append(p)
            print("failed:", p, e)

print(f"done in {time.time() - t0:.0f}s, failed: {len(failed)}")