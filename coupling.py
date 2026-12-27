import json, os
import igraph as ig
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import sparse
from statsmodels.stats.multitest import multipletests

TOPK = 10
topics = pd.read_csv("doc_topics_k12.csv", dtype={"family_id": str})[["family_id", "topic"]]
valid = set(topics.family_id)
rows, refs, member = [], {}, {}
with open("families.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        fid = d["family_id"]
        for m in d["records"]:
            member[m] = fid
        if fid not in valid:
            continue
        refs[fid] = d["cites"]
        codes = [c.replace(" ", "") for c in d["cpc"]]
        y = [c for c in codes if c.startswith("Y02")]
        j = set(d["jurisdictions"])
        rows.append({"family_id": fid, "year": int(d["filing_date"][:4]), "cn": int(j == {"CN"}),
                     "us": int("US" in j), "has_cpc": bool(codes), "y02": int(bool(y)),
                     "y02_strict": int(any(not c.startswith("Y02P90") for c in y))})
fam = pd.DataFrame(rows).merge(topics, on="family_id")
edges = pd.read_csv("internal_citations.csv", dtype=str)

def coupling_edges():
    ids = sorted(k for k in refs if refs[k])
    col, r, c = {}, [], []
    for i, fid in enumerate(ids):
        for ref in {member.get(x, x) for x in refs[fid]} - {fid}:
            r.append(i)
            c.append(col.setdefault(ref, len(col)))
    M = sparse.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(ids), len(col)))
    n = np.sqrt(np.asarray(M.sum(1)).ravel())
    M = sparse.diags(1 / np.maximum(n, 1)) @ M
    T, out = M.T.tocsr(), {}
    for start in range(0, len(ids), 2000):
        S = (M[start:start + 2000] @ T).tocsr()
        for k in range(S.shape[0]):
            i = start + k
            nb, w = S.indices[S.indptr[k]:S.indptr[k + 1]], S.data[S.indptr[k]:S.indptr[k + 1]]
            keep = nb != i
            nb, w = nb[keep], w[keep]
            for t in np.lexsort((nb, -w.round(10)))[:TOPK]:
                out[tuple(sorted((ids[i], ids[nb[t]])))] = float(w[t])
    return out

def measure(pairs, weights, directed, label):
    names = sorted({x for p in pairs for x in p})
    ix = {x: i for i, x in enumerate(names)}
    g = ig.Graph(len(names), [(ix[a], ix[b]) for a, b in pairs], directed=directed)
    if weights is not None:
        g.es["weight"] = weights
    comp = g.connected_components(mode="weak")
    keep = max(comp, key=len)
    g.vs["name"] = names
    g = g.induced_subgraph(keep)
    print(f"[{label}] nodes={g.vcount()} edges={g.ecount()} | computing exact betweenness ...", flush=True)
    pr = g.pagerank(damping=0.85, weights="weight" if weights is not None else None)
    u = g.as_undirected(mode="collapse") if directed else g
    bt = u.betweenness(directed=False)
    m = fam.merge(pd.DataFrame({"family_id": g.vs["name"], "pr": pr, "bt": bt}), on="family_id")
    for c in ("pr", "bt"):
        m[c + "_top"] = ((m.groupby("year")[c].rank(pct=True) > 0.9) & (m[c] > 0)).astype(int)
    return m

def citation(keep, label):
    e = edges[edges.citing_family.isin(keep) & edges.cited_family.isin(keep)]
    return measure(list(e.itertuples(index=False, name=None)), None, True, label)

nets = {"citation": citation(valid, "citation"),
        "incl_US": citation(set(fam[fam.us == 1].family_id), "includes US"),
        "no_CNonly": citation(set(fam[fam.cn == 0].family_id), "without CN only")}
bc = coupling_edges()
nets["coupling"] = measure(list(bc), list(bc.values()), False, "bibliographic coupling")

out = []
for name, m in nets.items():
    m[["family_id", "pr", "bt", "pr_top", "bt_top"]].to_csv(f"centrality_exact_{name}.csv", index=False)
    for y in ("y02", "y02_strict"):
        for x in ("pr_top", "bt_top"):
            d = m[m.has_cpc].copy()
            n0 = len(d)
            while True:
                keep = d.groupby("topic")[y].transform("sum").gt(0) & d.groupby("year")[y].transform("sum").gt(0)
                if keep.all():
                    break
                d = d[keep]
            cn = " + cn" if d.cn.nunique() > 1 else ""
            r = smf.glm(f"{y} ~ {x}{cn} + C(topic) + C(year)", d, family=sm.families.Binomial()).fit(maxiter=200)
            lo, hi = np.exp(r.conf_int().loc[x])
            out.append({"network": name, "x": x, "outcome": y, "n": len(d), "events": int(d[y].sum()),
                        "dropped": n0 - len(d), "OR": np.exp(r.params[x]), "lo": lo, "hi": hi,
                        "p": r.pvalues[x], "converged": r.converged})
res = pd.DataFrame(out)
ps = list(res.p)
if os.path.exists("robustness_v2.csv"):
    ps += list(pd.read_csv("robustness_v2.csv").p.fillna(1))
res["q_all"] = multipletests(ps, method="fdr_bh")[1][:len(res)]
res.to_csv("coupling_results.csv", index=False)
print("\n=== regression\n" + res.round(3).to_string(index=False))

for c in ("pr_top", "bt_top"):
    t = pd.DataFrame({name: m.groupby("topic")[c].mean() * 100 for name, m in nets.items()})
    t.insert(0, "share_%", fam.topic.value_counts(normalize=True).sort_index() * 100)
    t.to_csv(f"topic_{c}.csv")
    print(f"\n=== topic share in top 10% ({c})\n" + t.round(1).to_string())
