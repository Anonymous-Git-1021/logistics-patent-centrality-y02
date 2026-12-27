import json
import networkx as nx
import pandas as pd

K, BT_SAMPLE, SEED = 12, 2000, 42

fam = pd.DataFrame([json.loads(l) for l in open("families.jsonl", encoding="utf-8")])
fam["year"] = fam.filing_date.str[:4].astype(int)
fam["CN_only"] = fam.jurisdictions.apply(lambda j: set(j) == {"CN"})
fam["has_US"] = fam.jurisdictions.apply(lambda j: "US" in j)
topics = pd.read_csv(f"doc_topics_k{K}.csv", dtype={"family_id": str})
df = fam[["family_id", "year", "CN_only", "has_US"]].merge(topics, on="family_id")
edges = pd.read_csv("internal_citations.csv", dtype=str)

def centrality(keep, label):
    e = edges[edges.citing_family.isin(keep) & edges.cited_family.isin(keep)]
    G = nx.DiGraph()
    G.add_edges_from(e.itertuples(index=False, name=None))
    giant = max(nx.weakly_connected_components(G), key=len)
    G = G.subgraph(giant).copy()
    print(f"[{label}] nodes={G.number_of_nodes()} edges={G.number_of_edges()}", flush=True)
    pr = nx.pagerank(G, alpha=0.85)
    bt = nx.betweenness_centrality(G.to_undirected(), k=min(BT_SAMPLE, len(G)), seed=SEED)
    m = df[df.family_id.isin(G.nodes)].copy()
    m["pagerank"] = m.family_id.map(pr)
    m["betweenness"] = m.family_id.map(bt)
    for c in ("pagerank", "betweenness"):
        rank = m.groupby("year")[c].rank(pct=True, method="average")
        m[c + "_top10"] = (rank > 0.9) & (m[c] > 0)
    return m

def summarize(m):
    g = m.groupby("topic")
    return pd.DataFrame({
        "n_network": g.size(),
        "PR_mean_x1e5": g.pagerank.mean() * 1e5,
        "PR_top10_%": g.pagerank_top10.mean() * 100,
        "BT_mean_x1e5": g.betweenness.mean() * 1e5,
        "BT_top10_%": g.betweenness_top10.mean() * 100,
    })

main = centrality(set(df.family_id), "all")
main.to_csv("centrality_families.csv", index=False)

years = df.pivot_table(index="topic", columns="year", values="family_id", aggfunc="count", fill_value=0)
years.to_csv("topic_year_counts.csv")
first, last = years.columns.min(), years.columns.max()
base = pd.DataFrame({
    "n": df.groupby("topic").size(),
    "share_%": df.groupby("topic").size() / len(df) * 100,
    "CAGR_%": ((years[last] / years[first]) ** (1 / max(1, last - first)) - 1) * 100,
    "CN_only_%": df.groupby("topic").CN_only.mean() * 100,
    "US_%": df.groupby("topic").has_US.mean() * 100,
})

res = {
    "all": base.join(summarize(main)),
    "US_only_net": summarize(centrality(set(df[df.has_US].family_id), "includes US")),
    "no_CNonly_net": summarize(centrality(set(df[~df.CN_only].family_id), "without CN only")),
}
pd.set_option("display.width", 200)
for name, t in res.items():
    t.round(2).to_csv(f"topic_summary_{name}.csv")
    print(f"\n=== {name}\n{t.round(2).to_string()}")
print("\n=== annual counts\n", years.to_string())
