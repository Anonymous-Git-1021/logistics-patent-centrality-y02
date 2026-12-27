import re
s = open("robust2.py").read()
new = '''def centrality(keep):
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

'''
s, n1 = re.subn(r"def centrality\(keep.*?(?=nets = )", lambda _: new, s, flags=re.S)
s, n2 = re.subn(r"for seed in \(1, 2\):.*?(?=for y in \(\"y02\", \"y02_strict\"\):\n    for c)", "", s, flags=re.S)
s, n3 = re.subn(r'res\["q_BH"\] = .*\n', '''c = pd.read_csv("coupling_results.csv")
c = c[c.network == "coupling"]
c = pd.DataFrame({"spec": "coupling_" + c.x, "outcome": c.outcome, "n": c.n, "events": c.events,
                  "dropped": c.dropped, "OR": c.OR, "lo": c.lo, "hi": c.hi, "p": c.p, "converged": c.converged})
res = pd.concat([res, c], ignore_index=True)
res["q_BH"] = multipletests(res.p.fillna(1), method="fdr_bh")[1]
print("tests:", len(res))
''', s)
assert (n1, n2, n3) == (1, 1, 1), (n1, n2, n3)
s = s.replace("import networkx as nx", "import igraph as ig").replace("robustness_v2.csv", "robustness_final.csv")
open("robust_final.py", "w").write(s)
