import json, random
from collections import defaultdict
from itertools import combinations, product
import igraph as ig
import numpy as np
import pandas as pd

# Settings fixed before looking at results
FRACS, KEY_ROUTES, MIN_CASE, FREQ, CONS, PRI = [.01, .02, .05, .10, .15, .20], 10, 50, 3, 0.80, 0.50
random.seed(42); rng = np.random.default_rng(42); ig.set_random_number_generator(random)

info = {d["family_id"]: d for d in map(json.loads, open("families.jsonl", encoding="utf-8"))}
fw = pd.read_csv("family_framework.csv", dtype={"family_id": str}).set_index("family_id")
cen = pd.read_csv("centrality_exact_citation.csv", dtype={"family_id": str}).set_index("family_id")
E = pd.read_csv("internal_citations.csv", dtype=str)
E = [(a, b) for a, b in E.itertuples(index=False, name=None) if a in cen.index and b in cen.index]
names = list(cen.index); ix = {x: i for i, x in enumerate(names)}; N = len(names)
g = ig.Graph(N, [(ix[a], ix[b]) for a, b in E]).simplify()

# ---------- 1. Main path analysis (SPC), knowledge flows cited -> citing ----------
date = {n: info[n]["filing_date"] for n in names}
out, inn = defaultdict(list), defaultdict(list)
for a, b in {(a, b) for a, b in E if date[b] < date[a]}:
    out[b].append(a); inn[a].append(b)
order = sorted(set(out) | set(inn), key=lambda n: (date[n], n))
nb, nf = {}, {}
for v in order:
    nb[v] = sum(nb[u] for u in inn[v]) if inn[v] else 1
for v in reversed(order):
    nf[v] = sum(nf[u] for u in out[v]) if out[v] else 1
spc = {(u, v): nb[u] * nf[v] for u in order for v in out[u]}
top = sorted(spc, key=lambda e: (-spc[e], e))[:KEY_ROUTES]
path = set(top)
for u, v in top:
    while inn[u]:
        w = max(inn[u], key=lambda x: (spc[x, u], x)); path.add((w, u)); u = w
    while out[v]:
        w = max(out[v], key=lambda x: (spc[v, x], x)); path.add((v, w)); v = w
nodes = sorted({x for e in path for x in e}, key=lambda n: (date[n], n))
def com(n):
    return int(fw.community[n]) if n in fw.index else 0
def y02(n):
    return int(any(c.replace(" ", "").startswith("Y02") for c in info[n]["cpc"]))
mp = pd.DataFrame([{"family_id": n, "year": date[n][:4], "community": com(n), "y02": y02(n), "title": info[n]["title"][:80]} for n in nodes])
mp.to_csv("main_path_nodes.csv", index=False)
pd.DataFrame([{"from": u, "to": v, "spc_share": spc[u, v] / max(spc.values())} for u, v in path]).to_csv("main_path_edges.csv", index=False)
print(f"=== main path (key-route {KEY_ROUTES}): nodes={len(nodes)} links={len(path)} | Y02 nodes={mp.y02.sum()}")
print(mp.drop(columns="family_id").to_string(index=False))

# ---------- 2. Network disruption experiment ----------
def lcc(removed):
    h = g.copy(); h.delete_vertices(list(removed))
    return max(h.connected_components(mode="weak").sizes(), default=0) / N
base = lcc([])
rank = {"pagerank": np.argsort(-cen.pr.values, kind="stable"), "betweenness": np.argsort(-cen.bt.values, kind="stable"),
        "degree": np.argsort(-np.array(g.degree()), kind="stable")}
rows = []
for f in FRACS:
    k = int(N * f)
    r = {"removed_%": f * 100, **{s: lcc(o[:k].tolist()) / base for s, o in rank.items()}}
    r["random_mean"] = np.mean([lcc(rng.choice(N, k, replace=False).tolist()) / base for _ in range(50)])
    rows.append(r)
dis = pd.DataFrame(rows); dis.to_csv("disruption.csv", index=False)
print("\n=== largest component remaining (1 = intact)\n" + dis.round(3).to_string(index=False))
year = np.array([int(date[n][:4]) for n in names]); Y = np.array([y02(n) for n in names])
obs = lcc(np.flatnonzero(Y).tolist())
pools = {t: np.flatnonzero(year == t) for t in np.unique(year)}
sim = np.array([lcc([i for t, p in pools.items() for i in rng.choice(p, int(Y[p].sum()), replace=False).tolist()]) for _ in range(500)])
print(f"\nremove all Y02 families (n={Y.sum()}): LCC={obs:.4f} | year-matched random mean={sim.mean():.4f} "
      f"| two-sided p={min(1, 2 * min((np.sum(sim <= obs) + 1) / 501, (np.sum(sim >= obs) + 1) / 501)):.4f}")

# ---------- 3. fsQCA: cases = sub-communities ----------
div = pd.read_csv("novelty_families.csv", dtype={"family_id": str}).set_index("family_id").diversity
und = g.as_undirected(mode="collapse")
case = {}
for c, d in fw.groupby("community"):
    ids = [ix[n] for n in d.index]
    sub = und.induced_subgraph(ids)
    ids = sorted(ids)
    for k, members in enumerate(sub.community_multilevel()):
        if len(members) >= MIN_CASE:
            for m in members:
                case[ids[m]] = f"C{int(c)}-{k}"
ext = defaultdict(lambda: [0, 0])
for a, b in g.get_edgelist():
    for x, y in ((a, b), (b, a)):
        if x in case:
            ext[case[x]][0] += case.get(y) != case[x]; ext[case[x]][1] += 1
d = pd.DataFrame([{"case": s, "n": names[i], "pr": cen.pr_top.iloc[i], "recent": int(year[i] >= 2019),
                   "div": div.get(names[i], np.nan), "ipc": len({c.replace(" ", "")[:4] for c in info[names[i]]["ipc"]}),
                   "cpc": bool(info[names[i]]["cpc"]), "y02": Y[i]} for i, s in case.items()])
q = d.groupby("case")[["pr", "recent", "div", "ipc"]].mean()
q["open"] = [ext[s][0] / max(ext[s][1], 1) for s in q.index]
q["y02"] = d[d.cpc].groupby("case").y02.mean()
q = q.dropna()
def calibrate(x):
    lo, mid, hi = x.quantile([.05, .5, .95])
    z = np.where(x >= mid, 3 * (x - mid) / max(hi - mid, 1e-12), 3 * (x - mid) / max(mid - lo, 1e-12))
    v = 1 / (1 + np.exp(-z))
    return np.where(np.abs(v - .5) < 1e-9, .501, v)
F = pd.DataFrame({k: calibrate(q[k]) for k in q.columns}, index=q.index)
F.to_csv("fsqca_calibrated.csv"); q.to_csv("fsqca_raw.csv")
conds = ["pr", "recent", "div", "ipc", "open"]
print(f"\n=== fsQCA: cases={len(F)}")
def solve(y, label, cut):
    good = []
    for combo in product([0, 1], repeat=len(conds)):
        m = np.min([F[c] if b else 1 - F[c] for c, b in zip(conds, combo)], axis=0)
        n = int((m > .5).sum())
        if n >= FREQ:
            both = np.minimum(m, y).sum(); tri = np.minimum(np.minimum(m, y), 1 - y).sum()
            if both / m.sum() >= cut and (both - tri) / max(m.sum() - tri, 1e-12) >= PRI:
                good.append(combo)
    terms, primes = set(good), set()
    while terms:
        used, nxt = set(), set()
        for a, b in combinations(terms, 2):
            diff = [i for i in range(len(conds)) if a[i] != b[i]]
            if len(diff) == 1 and None not in (a[diff[0]], b[diff[0]]):
                nxt.add(a[:diff[0]] + (None,) + a[diff[0] + 1:]); used |= {a, b}
        primes |= terms - used; terms = nxt
    covers = lambda p, r: all(v is None or v == w for v, w in zip(p, r))
    chosen, left = [], set(good)
    while left:
        p = max(sorted(primes, key=str), key=lambda p: (sum(covers(p, r) for r in left), sum(v is None for v in p)))
        chosen.append(p); left -= {r for r in left if covers(p, r)}
    print(f"\n[{label} | consistency>={cut}] configurations: {len(chosen)}")
    total = np.zeros(len(F))
    for p in chosen:
        m = np.min([F[c] if v else 1 - F[c] for c, v in zip(conds, p) if v is not None] or [np.ones(len(F))], axis=0)
        total = np.maximum(total, m)
        text = " * ".join(c if v else "~" + c for c, v in zip(conds, p) if v is not None)
        print(f"  {text:35s} consistency={np.minimum(m, y).sum() / m.sum():.3f} coverage={np.minimum(m, y).sum() / y.sum():.3f}")
    if chosen:
        print(f"  solution consistency={np.minimum(total, y).sum() / total.sum():.3f} coverage={np.minimum(total, y).sum() / y.sum():.3f}")
for y, label in ((F.y02.values, "high Y02"), (1 - F.y02.values, "low Y02")):
    print(f"\nnecessity ({label})")
    for c in conds:
        for name, x in ((c, F[c].values), ("~" + c, 1 - F[c].values)):
            print(f"  {name:8s} consistency={np.minimum(x, y).sum() / y.sum():.3f}")
    for cut in (0.75, CONS, 0.85):
        solve(y, label, cut)
