"""CPC-missingness IPW analysis and supplementary tables. Run inside JKE_R1; writes to r1_out/."""
import json
import os

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

OUT = "r1_out"
CENTRALITY = "centrality_exact_citation.csv"  # exact betweenness, as in Section 3.3
os.makedirs(OUT, exist_ok=True)
ID = {"family_id": str}


def supplementary_tables():
    labels = pd.read_csv("community_labels.csv")
    terms = pd.read_csv("community_terms.csv")
    reps = pd.read_csv("community_representatives.csv")
    years = pd.read_csv("community_year_counts.csv")

    rows = []
    for r in labels.itertuples():
        t = terms[terms.community == r.community].sort_values("rank")
        words = t.term.astype(str).str.split()
        repeated = words.map(lambda w: len(set(w)) < len(w))  # e.g. "sorting sorting"
        reordered = words.map(lambda w: tuple(sorted(w))).duplicated()  # e.g. "management warehouse"
        t = t[~(repeated | reordered)].head(8)
        p = reps[reps.community == r.community].sort_values("links_within", ascending=False).head(5)
        rows.append({"ID": f"C{r.community}", "Community": r.label,
                     "Characteristic terms": "; ".join(t.term.astype(str)),
                     "Representative publications": "; ".join(p.publication.astype(str))})
    pd.DataFrame(rows).to_csv(f"{OUT}/TableS_communities.csv", index=False)

    y = years[years.community.isin(labels.community)].copy()
    y["Total"] = y.drop(columns="community").sum(axis=1)
    y.to_csv(f"{OUT}/TableS_annual_counts.csv", index=False)


def load():
    cen = pd.read_csv(CENTRALITY, dtype=ID)
    print(f"{CENTRALITY} columns: {list(cen.columns)} | rows: {len(cen)}")

    cen = cen.rename(columns={"pr": "pagerank", "bt": "betweenness",
                              "pr_top": "pagerank_top10", "bt_top": "betweenness_top10"})

    rows = []
    with open("families.jsonl", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            codes = [c.replace(" ", "") for c in d["cpc"]]
            y = [c for c in codes if c.startswith("Y02")]
            rows.append({"family_id": d["family_id"], "year": int(d["filing_date"][:4]),
                         "cn": int(set(d["jurisdictions"]) == {"CN"}),
                         "has_cpc": int(bool(codes)),
                         "y02": int(bool(y)),
                         "y02_strict": int(any(not c.startswith("Y02P90") for c in y)),
                         "n_app": np.log1p(len(d["applicants"])),
                         "n_ipc": np.log1p(len(d["ipc"])),
                         "n_cites": np.log1p(len(d["cites"])),
                         "n_jur": len(d["jurisdictions"])})
    df = pd.DataFrame(rows)

    for name in ("pagerank", "betweenness"):
        flag = f"{name}_top10"
        if flag not in cen.columns:
            if name not in cen.columns:
                raise SystemExit(f"'{name}' column not found in {CENTRALITY}. Please send its header.")
            year = cen.family_id.map(df.set_index("family_id").year)
            cen[flag] = cen.groupby(year)[name].rank(pct=True) > 0.9
        cen[flag] = cen[flag].astype(int)

    topics = pd.read_csv("doc_topics_k12.csv", dtype=ID)[["family_id", "topic"]]
    df = df.merge(cen[["family_id", "pagerank_top10", "betweenness_top10"]], on="family_id")
    return df.merge(topics, on="family_id")


def ipw(df):
    rate = df.groupby("cn").has_cpc.mean()
    print(f"\nnetwork n={len(df)} | with CPC={df.has_cpc.sum()} | CPC rate by CN-only:\n{rate.round(3)}")

    out = []
    for x in ("pagerank_top10", "betweenness_top10"):
        d = df.assign(central=df[x])
        preds = [c for c in ("central", "cn", "n_app", "n_ipc", "n_cites", "n_jur") if d[c].nunique() > 1]
        sel = smf.logit("has_cpc ~ " + " + ".join(preds) + " + C(topic) + C(year)", d).fit(disp=0, maxiter=200)
        prob = sel.predict(d)
        d["w"] = d.has_cpc.mean() / prob
        obs = d[d.has_cpc == 1].copy()
        obs["w"] = obs.w.clip(*obs.w.quantile([0.01, 0.99]))
        ess = obs.w.sum() ** 2 / (obs.w ** 2).sum()
        print(f"\n{x}: selection converged={sel.mle_retvals['converged']} "
              f"min p(CPC)={prob.min():.3f} weights {obs.w.min():.2f}-{obs.w.max():.2f} ESS={ess:.0f}")

        for y in ("y02", "y02_strict"):
            f = f"{y} ~ central + cn + C(topic) + C(year)"
            plain = smf.glm(f, obs, family=sm.families.Binomial()).fit()
            weighted = smf.glm(f, obs, family=sm.families.Binomial(),
                               var_weights=obs.w).fit(cov_type="HC1")
            for label, m in (("unweighted", plain), ("IPW", weighted)):
                lo, hi = np.exp(m.conf_int().loc["central"])
                out.append({"centrality": x, "outcome": y, "model": label, "n": len(obs),
                            "OR": np.exp(m.params["central"]), "lo": lo, "hi": hi,
                            "p": m.pvalues["central"]})
    res = pd.DataFrame(out)
    res.to_csv(f"{OUT}/TableS_ipw.csv", index=False)
    print("\n" + res.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    supplementary_tables()
    ipw(load())
    print(f"\nSaved to {OUT}/")