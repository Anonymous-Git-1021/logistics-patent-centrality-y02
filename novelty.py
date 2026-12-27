import json, random
from itertools import combinations
import igraph as ig
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from gensim.models import LdaModel
from scipy.stats import rankdata
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from statsmodels.stats.multitest import multipletests

# Pre-specified: 3-year window, >=2 in-corpus references, train <=2018, test 2019-2021
info = {d["family_id"]: d for d in map(json.loads, open("families.jsonl", encoding="utf-8"))}
topics = {f: int(t) for f, t in pd.read_csv("doc_topics_k12.csv", dtype={"family_id": str})[["family_id", "topic"]].values}
E = [(a, b) for a, b in pd.read_csv("internal_citations.csv", dtype=str).itertuples(index=False, name=None)
     if a in topics and b in topics]
date = {f: info[f]["filing_date"] for f in topics}
year = {f: int(d[:4]) for f, d in date.items()}
refs, fwd = {}, {}
for a, b in E:
    refs.setdefault(a, []).append(b)
    if date[b] <= date[a] <= str(year[b] + 3) + date[b][4:]:
        fwd[b] = fwd.get(b, 0) + 1

# Rao-Stirling diversity of cited topics
phi = normalize(LdaModel.load("lda_k12.model").get_topics())
dist = np.clip(1 - phi @ phi.T, 0, 1)
rows = []
for f, cited in refs.items():
    if len(cited) < 2:
        continue
    p = np.bincount([topics[c] - 1 for c in cited], minlength=len(dist)) / len(cited)
    d = info[f]
    codes = [c.replace(" ", "") for c in d["cpc"]]
    y = [c for c in codes if c.startswith("Y02")]
    rows.append({"family_id": f, "diversity": float(p @ dist @ p), "fwd3": fwd.get(f, 0),
        "year": year[f], "topic": topics[f], "cn": int(set(d["jurisdictions"]) == {"CN"}),
        "log_refs": np.log(len(d["cites"]) + 1), "n_internal": np.log(len(cited)),
        "n_ipc": len({c.replace(" ", "")[:4] for c in d["ipc"]}), "n_app": len(d["applicants"]),
        "has_cpc": bool(codes), "y02": int(bool(y)), "y02_strict": int(any(not c.startswith("Y02P90") for c in y))})
df = pd.DataFrame(rows)
df["z"] = (df.diversity - df.diversity.mean()) / df.diversity.std()
df.to_csv("novelty_families.csv", index=False)
def ctrl(d):  # drop controls that do not vary in the sample
    base = [c for c in ("log_refs", "n_internal", "n_ipc", "n_app", "cn") if d[c].nunique() > 1]
    return " + ".join(base + ["C(topic)", "C(year)"])

def count_model(formula, d, term):
    m = smf.negativebinomial(formula, d).fit(disp=0, maxiter=1000, method="bfgs", cov_type="HC1")
    if m.mle_retvals["converged"] and np.isfinite(m.bse[term]):
        return m
    print("note: negative binomial did not converge; using Poisson with robust SE")
    return smf.poisson(formula, d).fit(disp=0, maxiter=200, cov_type="HC1")

main = []
def report(name, m, term):
    lo, hi = np.exp(m.conf_int().loc[term])
    main.append({"test": name, "term": term, "n": int(m.nobs), "ratio": np.exp(m.params[term]),
                 "lo": lo, "hi": hi, "p": m.pvalues[term], "converged": m.mle_retvals["converged"], "model": type(m.model).__name__})

h1 = df[df.year <= 2018]
print(f"H1 sample n={len(h1)} | mean fwd3={h1.fwd3.mean():.2f} | variance={h1.fwd3.var():.2f} | zero={np.mean(h1.fwd3 == 0):.1%}")
report("H1 citations", count_model(f"fwd3 ~ z + {ctrl(h1)}", h1, "z"), "z")
m = count_model(f"fwd3 ~ z + I(z**2) + {ctrl(h1)}", h1, "I(z ** 2)")
report("H1 quadratic", m, "I(z ** 2)")
h2 = df[df.has_cpc]
for y in ("y02", "y02_strict"):
    d = h2.copy()
    while True:
        keep = d.groupby("topic")[y].transform("sum").gt(0) & d.groupby("year")[y].transform("sum").gt(0)
        if keep.all():
            break
        d = d[keep]
    report(f"H2 {y}", smf.logit(f"{y} ~ z + {ctrl(d)}", d).fit(disp=0, maxiter=200, cov_type="HC1"), "z")
    report(f"H2 {y} quadratic", smf.logit(f"{y} ~ z + I(z**2) + {ctrl(d)}", d).fit(disp=0, maxiter=200, cov_type="HC1"), "I(z ** 2)")

# H3: do bridges measured up to 2018 predict convergence in 2019-2021?
old = sorted({x for a, b in E if year[a] <= 2018 and year[b] <= 2018 for x in (a, b)})
ix = {x: i for i, x in enumerate(old)}
g = ig.Graph(len(old), [(ix[a], ix[b]) for a, b in E if a in ix and b in ix]).simplify()
random.seed(0)
ig.set_random_number_generator(random)
runs = [g.community_multilevel() for _ in range(10)]
best = max(runs, key=lambda c: c.modularity)
major = [c for c in sorted(best, key=len, reverse=True) if len(c) >= 0.01 * len(old)]
com = {old[i]: k for k, c in enumerate(major) for i in c}
K = len(major)

def convergence(citing_ok):
    single, both = np.zeros(K), np.zeros((K, K))
    for f, cited in refs.items():
        if citing_ok(year[f]):
            s = sorted({com[c] for c in cited if c in com})
            for i in s:
                single[i] += 1
            for i, j in combinations(s, 2):
                both[i, j] += 1
                both[j, i] += 1
    return both / np.maximum(np.sqrt(np.outer(single, single)), 1)

past, future = convergence(lambda y: y <= 2018), convergence(lambda y: y >= 2019)
text = [(info[f]["title"] + " " + info[f]["abstract"]).lower() for f in old]
X = TfidfVectorizer(stop_words="english", min_df=min(20, len(old) // 100 + 1), max_df=0.4, sublinear_tf=True).fit_transform(text)
C = normalize(np.vstack([np.asarray(X[c].mean(0)) for c in major]))
vol = np.array(g.degree())
apps = [{a.upper().strip() for i in c for a in info[old[i]]["applicants"]} for c in major]
S, A = np.zeros((K, K)), np.zeros((K, K))
for i, j in combinations(range(K), 2):
    other = set(major[j])
    links = sum(1 for v in major[i] for u in g.neighbors(v) if u in other)
    S[i, j] = S[j, i] = links / np.sqrt(vol[major[i]].sum() * vol[major[j]].sum())
    A[i, j] = A[j, i] = len(apps[i] & apps[j]) / max(1, np.sqrt(len(apps[i]) * len(apps[j])))
iu = np.triu_indices(K, 1)
def scale(M):
    v = M[iu]
    return (M - v.min()) / (v.max() - v.min() or 1)
size = np.sqrt(np.outer([len(c) for c in major], [len(c) for c in major]))
preds = {"bridge": (scale(S) + scale(C @ C.T) + scale(A)) / 3, "structural": S, "semantic": C @ C.T,
         "applicant": A, "past_convergence": past, "size": size}

def corr(x, y, z=None):
    x, y = rankdata(x), rankdata(y)
    if z is not None:
        z = rankdata(z)
        x = x - np.polyval(np.polyfit(z, x, 1), z)
        y = y - np.polyval(np.polyfit(z, y, 1), z)
    return np.corrcoef(x, y)[0, 1]

def qap(M, control=None, n=10000):
    rng = np.random.default_rng(42)
    z = None if control is None else control[iu]
    obs, hit = corr(M[iu], future[iu], z), 0
    for _ in range(n):
        p = rng.permutation(K)
        hit += abs(corr(M[iu], future[np.ix_(p, p)][iu], z)) >= abs(obs) - 1e-12
    return obs, (hit + 1) / (n + 1)

print(f"\nH3 communities (<=2018): {K} | pairs={len(iu[0])} | modularity={best.modularity:.3f}")
h3 = []
for name, M in preds.items():
    r, p = qap(M)
    h3.append({"predictor": name, "spearman": r, "qap_p": p})
r, p = qap(preds["bridge"], past)
h3.append({"predictor": "bridge | past_convergence", "spearman": r, "qap_p": p})
h3 = pd.DataFrame(h3)

res = pd.DataFrame(main)
res["q_BH"] = multipletests(list(res.p) + [h3.qap_p.iloc[-1]], method="fdr_bh")[1][:len(res)]
print("\n=== H1, H2 (ratio per 1 SD: IRR for citations, OR for Y02)\n" + res.round(4).to_string(index=False))
print("\n=== H3\n" + h3.round(4).to_string(index=False))
res.to_csv("h1_h2.csv", index=False)
h3.to_csv("h3.csv", index=False)
