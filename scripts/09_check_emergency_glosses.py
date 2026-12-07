import re
import pandas as pd

SPL = "data/asl_raw/ASL_Citizen/splits"
asl = pd.concat(
    [pd.read_csv(f"{SPL}/{s}.csv").assign(split=s) for s in ["train", "val", "test"]],
    ignore_index=True,
)
asl["gloss"] = asl["Gloss"].astype(str).str.strip().str.upper()

# Mots d'urgence candidats (on accepte aussi les variantes numérotées : HELP1, HELP2...)
CANDIDATES = [
    "HELP", "FIRE", "POLICE", "DOCTOR", "HOSPITAL", "EMERGENCY", "AMBULANCE",
    "DANGER", "SICK", "HURT", "PAIN", "ACCIDENT", "CALL", "STOP", "AFRAID",
    "DIE", "DEAD", "BLEED", "BREATHE", "NURSE", "RESCUE", "SAFE", "THIEF",
]

rows = []
for w in CANDIDATES:
    m = asl[asl["gloss"].str.fullmatch(rf"{w}\d*")]
    if m.empty:
        rows.append({"mot": w, "variantes": "-", "train": 0, "val": 0, "test": 0,
                     "total": 0, "signeurs": 0})
        continue
    c = m.groupby("split").size()
    rows.append({
        "mot": w,
        "variantes": ", ".join(sorted(m["gloss"].unique())),
        "train": int(c.get("train", 0)),
        "val": int(c.get("val", 0)),
        "test": int(c.get("test", 0)),
        "total": len(m),
        "signeurs": m["Participant ID"].nunique(),
    })

res = pd.DataFrame(rows).sort_values("total", ascending=False)
pd.set_option("display.width", 200)
print(res.to_string(index=False))

# Y a-t-il d'autres glosses qui contiennent ces mots ? (ex. HELPME, CALL911)
print("\nGlosses composées qui contiennent un mot d'urgence :")
for w in ["HELP", "FIRE", "POLICE", "EMERGENCY", "HOSPITAL"]:
    comp = sorted(g for g in asl["gloss"].unique()
                  if w in g and not re.fullmatch(rf"{w}\d*", g))
    print(f"  {w}: {comp[:10]}")