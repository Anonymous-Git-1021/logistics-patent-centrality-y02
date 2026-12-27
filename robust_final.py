import json, os
import igraph as ig
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

BT_SAMPLE = 5000
rows = []
with open("families.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        codes = [c.replace(" ", "") for c in d["cpc"]]
        y = [c for c in codes if c.startswith("Y02")]
        j = set(d["jurisdictions"])
        rows.append({"family_id": d["family_id"], "year": int(d["filing_date"][:4]),
                     "cn": int(j == {"CN"}), "us": int("US" in j), "has_cpc": bool(codes),
                     "y02": int(bool(y)), "y02_strict": int(any(not c.startswith("Y02P90") for c in y))})
fam = pd.DataFrame(rows)
edges = pd.read_csv("internal_citations.csv", dtype=str)
fam = fam[fam.family_id.isin(pd.read_csv("doc_topics_k12.csv", dtype={"family_id": str}).family_id)]

def centrality(keep):
    e = edges[edges.citing_family.isin(keep) & edges.cited_family.isin(keep)]
    names = sorted(set(e.citing_family) | set(e.cited_family))
    ix = {x: i for i, x in enumerate(names)}
    g = ig.Graph(len(names), [(ix[a], ix[b]) for a, b in zip(e.citing_family, e.cited_family)], directed=True)
    g.vs["name"] = names
    g = g.induced_subgraph(max(g.connected_components(mode="weak"), key=len))
    print(f"computing exact centrality: {g.vcount()} nodes", flush=True)
    m = fam[fam.family_id.isin(g.vs["name"])].copy()
    for name, v in (("pr", g.pagerank(damping=0.85)),
                    ("bt", g.as_undirected(mode="collapse").betweenness(directed=False)),
                    ("indeg", g.indegree())):
        m[name] = m.family_id.map(dict(zip(g.vs["name"], v)))
        m[name + "_rank"] = m.groupby("year")[name].rank(pct=True)
    return m

nets = {"all": centrality(set(fam.family_id)),
        "incl_US": centrality(set(fam[fam.us == 1].family_id)),
        "no_CNonly": centrality(set(fam[fam.cn == 0].family_id))}

out = []
def run(spec, data, k, x, y):
    path = f"doc_topics_k{k}.csv"
    d = data[data.has_cpc].merge(pd.read_csv(path, dtype={"family_id": str})[["family_id", "topic"]], on="family_id").copy()
    d["central"] = x(d).astype(float)
    cn = " + cn" if d.cn.nunique() > 1 else ""
    row = {"spec": spec, "outcome": y, "n": len(d), "events": int(d[y].sum())}
    while True:
        keep = d.groupby("topic")[y].transform("sum").gt(0) & d.groupby("year")[y].transform("sum").gt(0)
        if keep.all():
            break
        d = d[keep]
    row["dropped"] = row["n"] - len(d)
    try:
        m = smf.glm(f"{y} ~ central{cn} + C(topic) + C(year)", d, family=sm.families.Binomial()).fit(maxiter=200)
        lo, hi = np.exp(m.conf_int().loc["central"])
        row.update(OR=np.exp(m.params["central"]), lo=lo, hi=hi, p=m.pvalues["central"],
                   converged=m.converged)
    except Exception as err:
        row["error"] = type(err).__name__
    out.append(row)

def top(col, q):
    return lambda d: (d[col + "_rank"] > q) & (d[col] > 0)

a = nets["all"]
for y in ("y02", "y02_strict"):
    for c in ("pr", "bt", "indeg"):
        for q, label in ((0.95, "top5"), (0.90, "top10"), (0.80, "top20")):
            run(f"{c}_{label}", a, 12, top(c, q), y)
        run(f"{c}_percentile", a, 12, lambda d, c=c: d[c + "_rank"], y)
    for c in ("pr", "bt"):
        for name in ("incl_US", "no_CNonly"):
            run(f"{c}_top10_{name}", nets[name], 12, top(c, 0.9), y)
        run(f"{c}_top10_CNonly_sample", a[a.cn == 1], 12, top(c, 0.9), y)
        run(f"{c}_top10_2012-16", a[a.year <= 2016], 12, top(c, 0.9), y)
        run(f"{c}_top10_2017-21", a[a.year >= 2017], 12, top(c, 0.9), y)
        for k in (7, 18):
            if os.path.exists(f"doc_topics_k{k}.csv"):
                run(f"{c}_top10_k{k}", a, k, top(c, 0.9), y)

res = pd.DataFrame(out)
c = pd.read_csv("coupling_results.csv")
c = c[c.network == "coupling"]
c = pd.DataFrame({"spec": "coupling_" + c.x, "outcome": c.outcome, "n": c.n, "events": c.events,
                  "dropped": c.dropped, "OR": c.OR, "lo": c.lo, "hi": c.hi, "p": c.p, "converged": c.converged})
res = pd.concat([res, c], ignore_index=True)
res["q_BH"] = multipletests(res.p.fillna(1), method="fdr_bh")[1]
print("tests:", len(res))
res.to_csv("robustness_final.csv", index=False)
print(res.round(3).to_string(index=False))
