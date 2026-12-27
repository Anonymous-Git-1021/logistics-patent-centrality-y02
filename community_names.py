import json
import pandas as pd

m = pd.read_csv("family_framework.csv", dtype={"family_id": str})
info = {d["family_id"]: d for d in map(json.loads, open("families.jsonl", encoding="utf-8"))}
for c, d in m.groupby("community"):
    j = [set(info[f]["jurisdictions"]) for f in d.family_id]
    print(f"\n=== C{c} | n={len(d)} | CN only {sum(x == {'CN'} for x in j)/len(j):.0%} | includes US {sum('US' in x for x in j)/len(j):.0%}")
    for f, pr in d.nlargest(6, "pr")[["family_id", "pr"]].itertuples(index=False, name=None):
        print(f"  [{f}] {info[f]['title']}")
