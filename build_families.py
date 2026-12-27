import csv, json, random

SRC, SEED, N_SAMPLE = "lens-all.jsonl", 42, 100

def get(d, *keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d

def english(items):
    texts = [x.get("text", "") for x in (items or [])
             if isinstance(x, dict) and str(x.get("lang", "")).lower() == "en"]
    return max(texts, key=len, default="").strip()

families, member_to_family = {}, {}
with open(SRC, encoding="utf-8-sig") as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        members = {m["lens_id"] for m in (get(r, "families", "simple_family", "members") or []) if m.get("lens_id")}
        members.add(r["lens_id"])
        fid = next((member_to_family[m] for m in sorted(members) if m in member_to_family), min(members))
        for m in members:
            member_to_family[m] = fid
        d = families.setdefault(fid, {"title": "", "abstract": "", "filing_date": "9999",
             "records": set(), "jurisdictions": set(), "ipc": set(), "cpc": set(),
             "applicants": set(), "cites": set(), "cited_by": set()})
        d["records"].add(r["lens_id"])
        d["jurisdictions"].add(r.get("jurisdiction"))
        d["filing_date"] = min(d["filing_date"], get(r, "biblio", "application_reference", "date") or "9999")
        for key, value in (("title", english(get(r, "biblio", "invention_title"))),
                           ("abstract", english(r.get("abstract")))):
            if (len(value), value) > (len(d[key]), d[key]):
                d[key] = value
        for key, block in (("ipc", "classifications_ipcr"), ("cpc", "classifications_cpc")):
            d[key].update(c["symbol"] for c in (get(r, "biblio", block, "classifications") or []) if c.get("symbol"))
        d["applicants"].update(n for a in (get(r, "biblio", "parties", "applicants") or [])
                               if (n := get(a, "extracted_name", "value")))
        d["cites"].update(i for c in (get(r, "biblio", "references_cited", "citations") or [])
                          if (i := get(c, "patcit", "lens_id")))
        d["cited_by"].update(p["lens_id"] for p in (get(r, "biblio", "cited_by", "patents") or []) if p.get("lens_id"))

edges = set()
for fid, d in families.items():
    for i in d["cites"]:
        other = member_to_family.get(i)
        if other in families and other != fid:
            edges.add((fid, other))
    for i in d["cited_by"]:
        other = member_to_family.get(i)
        if other in families and other != fid:
            edges.add((other, fid))

with open("families.jsonl", "w", encoding="utf-8") as out:
    for fid in sorted(families):
        d = families[fid]
        row = {k: sorted(x for x in v if x) if isinstance(v, set) else v for k, v in d.items()}
        out.write(json.dumps({"family_id": fid, **row}, ensure_ascii=False) + "\n")

with open("internal_citations.csv", "w", newline="", encoding="utf-8") as out:
    w = csv.writer(out)
    w.writerow(["citing_family", "cited_family"])
    w.writerows(sorted(edges))

eligible = sorted(k for k, d in families.items() if d["title"] and d["abstract"])
sample = random.Random(SEED).sample(eligible, min(N_SAMPLE, len(eligible)))
for rater in ("rater1", "rater2"):
    with open(f"precision_{rater}.csv", "w", newline="", encoding="utf-8-sig") as out:
        w = csv.writer(out)
        w.writerow(["family_id", "title", "abstract", "relevant(1/0)", "note"])
        for fid in sample:
            w.writerow([fid, families[fid]["title"], families[fid]["abstract"], "", ""])

linked = {x for e in edges for x in e}
print(f"families: {len(families)}")
print(f"with English title and abstract: {len(eligible)}")
print(f"internal citation edges: {len(edges)}")
print(f"families with at least one internal citation: {len(linked)} ({len(linked)/len(families):.1%})")
