import json, random, re
from itertools import combinations
import igraph as ig
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

MIN_SHARE, SEEDS, DRAWS = 0.01, range(10), 10000
DICT = {  # fixed before looking at results
 "resource": r"energy[- ]?(saving|efficien)|sav(e|es|ing) (energy|materials?)|(reduc\w+) (of )?waste|waste reduction|power consumption|\breus(e|able|ing)|recycl",
 "environment": r"carbon|emissions?\b|pollut|environment(al)? protection|environment(ally)?[- ]friendly|eco[- ]friendly|green (logistics|packag)|new energy|electric vehicle",
 "social": r"safety(?! stock)|injur|accident|labou?r[- ](intensity|saving)|accessib|elderly|disabled|employment"}

fams = [json.loads(l) for l in open("families.jsonl", encoding="utf-8")]
topics = dict(pd.read_csv("doc_topics_k12.csv", dtype={"family_id": str})[["family_id", "topic"]].values)
edges = pd.read_csv("internal_citations.csv", dtype=str)
cen = pd.read_csv("centrality_exact_citation.csv", dtype={"family_id": str}).set_index("family_id")
info = {d["family_id"]: d for d in fams if d["family_id"] in cen.index}

# 1. Louvain communities on the main citation network
names = list(cen.index)
ix = {x: i for i, x in enumerate(names)}
E = [(ix[a], ix[b]) for a, b in edges.itertuples(index=False, name=None) if a in ix and b in ix]
g = ig.Graph(len(names), E).simplify()
runs = []
for s in SEEDS:
    random.seed(s)
    ig.set_random_number_generator(random)
    runs.append(g.community_multilevel())
best = max(runs, key=lambda c: c.modularity)
stab = np.mean([ig.compare_communities(a, b, method="nmi") for a, b in combinations(runs, 2)])
major = [c for c in sorted(best, key=len, reverse=True) if len(c) >= MIN_SHARE * len(names)]
label = {names[i]: k + 1 for k, c in enumerate(major) for i in c}
nmi = ig.compare_communities(best.membership, [topics[n] for n in names], method="nmi")
print(f"modularity={best.modularity:.3f} | all communities={len(best)} | major={len(major)} "
      f"| coverage={len(label)/len(names):.1%} | stability NMI={stab:.3f} | NMI with LDA={nmi:.3f}")

# 2. community profile
m = pd.DataFrame({"family_id": names})
m["community"] = m.family_id.map(label)
m = m.join(cen, on="family_id")
m["year"] = [int(info[n]["filing_date"][:4]) for n in names]
m["topic"] = [topics[n] for n in names]
m["ipc_index"] = [len({c.replace(" ", "")[:4] for c in info[n]["ipc"]}) for n in names]
text = [(info[n]["title"] + " " + info[n]["abstract"]).lower() for n in names]
for k, p in DICT.items():
    rx = re.compile(p)
    m[k] = [int(bool(rx.search(t))) for t in text]
cpc = [[c.replace(" ", "") for c in info[n]["cpc"]] for n in names]
m["y02"] = [np.nan if not c else float(any(x.startswith("Y02") for x in c)) for c in cpc]
m = m.dropna(subset=["community"]).astype({"community": int})
G = m.groupby("community")
years = m.pivot_table(index="community", columns="year", values="family_id", aggfunc="count", fill_value=0)
prof = pd.DataFrame({"n": G.size(), "share_%": G.size() / len(m) * 100,
    "CAGR_%": ((years[2021] / years[2012].replace(0, np.nan)) ** (1 / 9) - 1) * 100,
    "PR_top10_%": G.pr_top.mean() * 100, "BT_top10_%": G.bt_top.mean() * 100,
    "IPC_index": G.ipc_index.mean(), "Y02_%": G.y02.mean() * 100,
    **{k + "_%": G[k].mean() * 100 for k in DICT}})
vol = np.array(g.degree())
for c, nodes in enumerate(major, 1):
    inner = g.induced_subgraph(nodes).ecount()
    cut = vol[nodes].sum() - 2 * inner
    prof.loc[c, "conductance"] = cut / vol[nodes].sum()
print("\n=== community profile\n" + prof.round(2).to_string())
top_topic = pd.crosstab(m.community, m.topic, normalize="index") * 100
print("\n=== main LDA topics per community (%)")
for c, r in top_topic.iterrows():
    print(c, ", ".join(f"T{t} {v:.0f}" for t, v in r.sort_values(ascending=False).head(3).items()))
print(f"\nphi(resource, environment)={m.resource.corr(m.environment):.3f}")
print("dictionary vs Y02 (share of Y02=1, by dictionary 0/1)")
for k in DICT:
    print(k, (m.groupby(k).y02.mean() * 100).round(2).to_dict())

# 3. bridge strength
X = TfidfVectorizer(stop_words="english", min_df=min(20, len(text) // 100 + 1), max_df=0.4, sublinear_tf=True).fit_transform(text)
row = {n: i for i, n in enumerate(names)}
cent = {c: normalize(np.asarray(X[[row[n] for n in d.family_id]].mean(0))) for c, d in G}
apps = {c: {a.upper().strip() for n in d.family_id for a in info[n]["applicants"]} for c, d in G}
pairs = []
for i, j in combinations(sorted(cent), 2):
    a, b = major[i - 1], major[j - 1]
    bset = set(b)
    links = sum(1 for v in a for u in g.neighbors(v) if u in bset)
    pairs.append({"i": i, "j": j, "links": links,
        "structural": links / np.sqrt(vol[a].sum() * vol[b].sum()),
        "semantic": (cent[i] @ cent[j].T).item(),
        "applicant": len(apps[i] & apps[j]) / max(1, np.sqrt(len(apps[i]) * len(apps[j])))})
B = pd.DataFrame(pairs)
cols = ["structural", "semantic", "applicant"]
Z = (B[cols] - B[cols].min()) / (B[cols].max() - B[cols].min()).replace(0, 1)
B["bridge"] = Z.mean(axis=1)
W = np.random.default_rng(42).dirichlet([1, 1, 1], DRAWS)
S = Z.values @ W.T
rank = (-S).argsort(0).argsort(0)
B["top1_%"] = (rank == 0).mean(1) * 100
B["top3_%"] = (rank < 3).mean(1) * 100
rho = [spearmanr(B.bridge, S[:, k])[0] for k in range(0, DRAWS, 20)]
B = B.sort_values("bridge", ascending=False)
print(f"\n=== bridge strength (top 10 of {len(B)}) | Spearman vs equal weights: median={np.median(rho):.3f}, min={np.min(rho):.3f}")
print(B.head(10).round(3).to_string(index=False))
prof.to_csv("community_profile.csv")
B.to_csv("bridge_strength.csv", index=False)
m.to_csv("family_framework.csv", index=False)
