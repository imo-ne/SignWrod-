import re
import pandas as pd
from collections import Counter

# ---- ADJUST THESE after inspecting the How2Sign file ----
H2S_FILE = "data/how2sign/how2sign_train.csv"
H2S_SEP = "\t"
H2S_SENT_COL = "SENTENCE"                              # check the column name
# ---------------------------------------------------------
STOP = {
    "to", "and", "that", "in", "on", "at", "for", "from", "with",
    "you", "your", "we", "our", "my", "me", "he",
    "these", "which", "any", "than", "so", "then",
}
# ASL Citizen columns (confirmed)
COL_VIDEO = "Video file"
COL_GLOSS = "Gloss"
COL_SIGNER = "Participant ID"

N_WORDS = 100
MIN_PER_SPLIT = {"train": 8, "val": 3, "test": 8}

# 1. How2Sign word frequencies
h2s = pd.read_csv(H2S_FILE, sep=H2S_SEP)
print("How2Sign columns:", h2s.columns.tolist())
freq = Counter(
    w
    for s in h2s[H2S_SENT_COL].dropna()
    for w in re.findall(r"[a-z']+", s.lower())
)
print("How2Sign distinct words:", len(freq))

# 2. ASL Citizen splits
frames = []
for s in ["train", "val", "test"]:
    d = pd.read_csv(f"data/asl_raw/ASL_Citizen/splits/{s}.csv")
    d["split"] = s
    frames.append(d)
asl = pd.concat(frames, ignore_index=True)

# keep only single-word, purely alphabetic glosses
asl["word"] = asl[COL_GLOSS].astype(str).str.strip().str.lower()
asl = asl[asl["word"].str.fullmatch(r"[a-z]+")].copy()
print("videos with single-word glosses:", len(asl))

# 3. check that no signer appears in more than one split
sig = asl.groupby("split")[COL_SIGNER].apply(set)
for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
    print(f"signer overlap {a}/{b}:", len(sig[a] & sig[b]))

# 4. words with enough videos in every split
counts = asl.groupby(["word", "split"]).size().unstack(fill_value=0)
ok = counts[
    (counts["train"] >= MIN_PER_SPLIT["train"])
    & (counts["val"] >= MIN_PER_SPLIT["val"])
    & (counts["test"] >= MIN_PER_SPLIT["test"])
].index

# 5. most frequent in How2Sign among the eligible words
cands = sorted(ok, key=lambda w: freq.get(w, 0), reverse=True)
vocab = [w for w in cands if freq.get(w, 0) > 0 and w not in STOP][:N_WORDS]
print(len(ok), "eligible words;", len(vocab), "selected")
print(vocab)

# 6. save
subset = asl[asl["word"].isin(vocab)].copy()
subset["zip_path"] = subset[COL_VIDEO].apply(
    lambda v: v if str(v).startswith("ASL_Citizen")
    else f"ASL_Citizen/videos/{v}"
)
subset = subset.rename(columns={COL_SIGNER: "signer"})
subset[["zip_path", "word", "signer", "split"]].to_csv(
    "data/subset.csv", index=False
)
with open("data/vocab.txt", "w") as f:
    f.write("\n".join(vocab))

print(subset.shape[0], "videos in subset")
print(subset.groupby("split").size())