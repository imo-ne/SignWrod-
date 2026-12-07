import os
import pandas as pd
from remotezip import RemoteZip

URL = "https://download.microsoft.com/download/b/8/8/b88c0bae-e6c1-43e1-8726-98cf5af36ca4/ASL_Citizen.zip"
OUT = "data/asl_raw"

with RemoteZip(URL) as z:
    for s in ["train", "val", "test"]:
        z.extract(f"ASL_Citizen/splits/{s}.csv", OUT)

dfs = {}
for s in ["train", "val", "test"]:
    dfs[s] = pd.read_csv(f"{OUT}/ASL_Citizen/splits/{s}.csv")
    print(s, dfs[s].shape)

print(dfs["train"].columns.tolist())
print(dfs["train"].head())