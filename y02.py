import json, os
import pandas as pd

rows = []
with open("families.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        codes = [c.replace(" ", "") for c in d["cpc"]]
        rows.append({"family_id": d["family_id"],
                     "group": "CN only" if set(d["jurisdictions"]) == {"CN"} else "other",
                     "has_cpc": bool(codes),
                     **{s: any(c.startswith(s) for c in codes) for s in ("Y02", "Y02T", "Y02P", "Y02W", "Y02E", "Y02B")}})
df = pd.DataFrame(rows).merge(pd.read_csv("doc_topics_k12.csv", dtype={"family_id": str}), on="family_id")

print("CPC coverage (%)\n", (df.groupby("group").has_cpc.mean() * 100).round(1).to_string())
c = df[df.has_cpc]
print(f"\nfamilies with CPC: {len(c)} | with Y02: {int(c.Y02.sum())} ({c.Y02.mean():.1%})")
t = c.groupby("topic")[["Y02", "Y02T", "Y02P", "Y02W", "Y02E", "Y02B"]].mean() * 100
t.insert(0, "n_cpc", c.groupby("topic").size())
print("\nY02 share by topic (%)\n", t.round(2).to_string())
print("\nby topic and group (%)\n", (c.pivot_table(index="topic", columns="group", values="Y02") * 100).round(2).to_string())
t.to_csv("y02_by_topic.csv")

if os.path.exists("centrality_families.csv"):
    m = c.merge(pd.read_csv("centrality_families.csv", dtype={"family_id": str})
                [["family_id", "pagerank_top10", "betweenness_top10"]], on="family_id")
    for col in ("pagerank_top10", "betweenness_top10"):
        g = m.groupby(["group", col]).Y02.agg(["size", "mean"])
        print(f"\nY02 by {col}\n", g.to_string())
