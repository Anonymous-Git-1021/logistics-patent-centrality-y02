import json, re
from collections import Counter
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

TOP_TERMS, TOP_PAT, PRIOR = 15, 5, 1000.0
STOP = set(ENGLISH_STOP_WORDS) | set("""invention utility model method methods system systems device devices
apparatus said wherein comprises comprising comprise provided provides providing include includes including
disclosed discloses present embodiment embodiments according plurality based used using use thereof therein
following steps step disclosure relates relating arranged connected logistics figure figures fig drawing drawings selected solution solved problem""".split())

fw = pd.read_csv("family_framework.csv", dtype={"family_id": str})
info = {d["family_id"]: d for d in map(json.loads, open("families.jsonl", encoding="utf-8"))}
com = dict(zip(fw.family_id, fw.community.astype(int)))
ids = list(fw.family_id)
texts = [" ".join(t for t in re.findall(r"[a-z]{3,}", (info[i]["title"] + " " + info[i]["abstract"]).lower())
                  if t not in STOP) for i in ids]
vec = CountVectorizer(binary=True, ngram_range=(1, 2), min_df=min(20, len(ids) // 100 + 1), max_df=0.4)
X = vec.fit_transform(texts)
V = vec.get_feature_names_out()
total = np.asarray(X.sum(0)).ravel().astype(float)
prior = total / total.sum() * PRIOR

# within-community degree: representative patents are chosen by this, not by any outcome variable
nb = {i: set() for i in ids}
for a, b in pd.read_csv("internal_citations.csv", dtype=str).itertuples(index=False, name=None):
    if a != b and a in com and b in com and com[a] == com[b]:
        nb[a].add(b)
        nb[b].add(a)
reps = {c: sorted(d.family_id, key=lambda f: (-len(nb[f]), f))[:TOP_PAT] for c, d in fw.groupby("community")}

want = {r: f for fs in reps.values() for f in fs for r in info[f]["records"]}
pub = {}
rank = {"US": 0, "EP": 1}
with open("lens-all.jsonl", encoding="utf-8-sig") as src:
    for line in src:
        if not line.strip():
            continue
        r = json.loads(line)
        f = want.get(r.get("lens_id"))
        if f:
            key = (rank.get(r.get("jurisdiction"), 2), str(r.get("jurisdiction")), str(r.get("doc_number")))
            if f not in pub or key < pub[f][0]:
                pub[f] = (key, f'{r.get("jurisdiction")} {r.get("doc_number")} {r.get("kind") or ""}'.strip(), r["lens_id"])

terms_out, reps_out = [], []
for c, d in fw.groupby("community"):
    mask = (fw.community == c).values
    yc = np.asarray(X[mask].sum(0)).ravel().astype(float)
    yr = total - yc
    nc, nr = yc.sum(), yr.sum()
    delta = np.log((yc + prior) / (nc + PRIOR - yc - prior)) - np.log((yr + prior) / (nr + PRIOR - yr - prior))
    z = delta / np.sqrt(1 / (yc + prior) + 1 / (yr + prior))
    top = np.argsort(-z, kind="stable")[:TOP_TERMS]
    n, rest = mask.sum(), len(ids) - mask.sum()
    for k, j in enumerate(top, 1):
        terms_out.append({"community": int(c), "rank": k, "term": V[j], "z": round(z[j], 1),
                          "in_%": round(yc[j] / n * 100, 1), "out_%": round(yr[j] / max(rest, 1) * 100, 1)})
    ipc = Counter(s for f in d.family_id for s in {x.replace(" ", "")[:4] for x in info[f]["ipc"]})
    j = [set(info[f]["jurisdictions"]) for f in d.family_id]
    topic = d.topic.value_counts(normalize=True).head(3)
    print(f"\n=== C{int(c)} | n={n} | CN only {np.mean([x == {'CN'} for x in j]):.0%} | includes US {np.mean(['US' in x for x in j]):.0%}")
    print("topics: " + ", ".join(f"T{int(t)} {v:.0%}" for t, v in topic.items()))
    print("IPC: " + ", ".join(f"{s} {v / n:.0%}" for s, v in ipc.most_common(4)))
    print("terms: " + ", ".join(f"{V[t]} ({yc[t] / n:.0%}/{yr[t] / max(rest, 1):.0%})" for t in top))
    for f in reps[c]:
        _, number, lens = pub.get(f, (None, "not found", f))
        reps_out.append({"community": int(c), "publication": number, "lens_id": lens, "family_id": f,
                         "links_within": len(nb[f]), "title": info[f]["title"]})
        print(f"  - {number} | {lens} | deg={len(nb[f])} | {info[f]['title'][:90]}")

pd.DataFrame(terms_out).to_csv("community_terms.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(reps_out).to_csv("community_representatives.csv", index=False, encoding="utf-8-sig")
