import json, os
import networkx as nx
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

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

def centrality(keep):
    e = edges[edges.citing_family.isin(keep) & edges.cited_family.isin(keep)]
    G = nx.DiGraph()
    G.add_edges_from(e.itertuples(index=False, name=None))
    G = G.subgraph(max(nx.weakly_connected_components(G), key=len)).copy()
    pr = nx.pagerank(G, alpha=0.85)
    bt = nx.betweenness_centrality(G.to_undirected(), k=min(2000, len(G)), seed=42)
    cited = dict(G.in_degree())
    m = fam[fam.family_id.isin(G.nodes)].copy()
    for name, v in (("pr", pr), ("bt", bt), ("indeg", cited)):
        m[name] = m.family_id.map(v)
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
    try:
        m = smf.logit(f"{y} ~ central{cn} + C(topic) + C(year)", d).fit(disp=0, maxiter=200)
        lo, hi = np.exp(m.conf_int().loc["central"])
        row.update(OR=np.exp(m.params["central"]), lo=lo, hi=hi, p=m.pvalues["central"],
                   converged=m.mle_retvals["converged"])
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
res.to_csv("robustness.csv", index=False)
print(res.round(3).to_string(index=False))
