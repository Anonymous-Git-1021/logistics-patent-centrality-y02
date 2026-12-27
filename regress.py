import json
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

rows = []
with open("families.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        codes = [c.replace(" ", "") for c in d["cpc"]]
        if codes:
            y = [c for c in codes if c.startswith("Y02")]
            rows.append({"family_id": d["family_id"], "year": int(d["filing_date"][:4]),
                         "cn": int(set(d["jurisdictions"]) == {"CN"}),
                         "y02": int(bool(y)),
                         "y02_strict": int(any(not c.startswith("Y02P90") for c in y))})
df = pd.DataFrame(rows)
for path, cols in (("doc_topics_k12.csv", ["family_id", "topic"]),
                   ("centrality_families.csv", ["family_id", "pagerank_top10", "betweenness_top10"])):
    df = df.merge(pd.read_csv(path, dtype={"family_id": str})[cols], on="family_id")
print(f"n={len(df)} | Y02={df.y02.mean():.2%} | Y02 without Y02P90={df.y02_strict.mean():.2%}")

for y in ("y02", "y02_strict"):
    for x in ("pagerank_top10", "betweenness_top10"):
        df["central"] = df[x].astype(int)
        m = smf.logit(f"{y} ~ central + cn + C(topic) + C(year)", df).fit(disp=0, maxiter=200)
        lo, hi = np.exp(m.conf_int().loc["central"])
        print(f"{y:11s} {x:18s} OR={np.exp(m.params['central']):.3f} "
              f"95% CI {lo:.3f}-{hi:.3f} p={m.pvalues['central']:.4f} converged={m.mle_retvals['converged']}")

print("\nY02 without Y02P90, by topic (%)")
print((df.groupby("topic").y02_strict.mean() * 100).round(2).to_string())
