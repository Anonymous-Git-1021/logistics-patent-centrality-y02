import json, sys
from collections import Counter

path = sys.argv[1] if len(sys.argv) > 1 else "lens-2012.jsonl"
rows, bad = [], 0
with open(path, encoding="utf-8-sig") as f:
    for line in f:
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
n = len(rows)
if n == 0:
    sys.exit("No records read. Check the file format (JSON Lines).")

def get(d, *keys):
    for k in keys:
        d = d.get(k) if isinstance(d, dict) else None
    return d

def langs(items):
    return {str(x.get("lang", "?")).lower() for x in (items or []) if isinstance(x, dict)}

fields = {
    "title": lambda r: get(r, "biblio", "invention_title"),
    "abstract": lambda r: r.get("abstract"),
    "claims": lambda r: r.get("claims"),
    "applicants": lambda r: get(r, "biblio", "parties", "applicants"),
    "IPC": lambda r: get(r, "biblio", "classifications_ipcr", "classifications"),
    "CPC": lambda r: get(r, "biblio", "classifications_cpc", "classifications"),
    "backward citations": lambda r: get(r, "biblio", "references_cited", "citations"),
    "forward citations": lambda r: get(r, "biblio", "cited_by", "patents"),
    "simple family": lambda r: get(r, "families", "simple_family", "members"),
    "legal status": lambda r: get(r, "legal_status", "patent_status"),
}

ids = [r.get("lens_id") for r in rows]
print(f"records: {n} | unique lens_id: {len(set(ids))} | broken lines: {bad}")

dates = sorted(d for d in (get(r, "biblio", "application_reference", "date") for r in rows) if d)
print(f"filing date: {dates[0] if dates else None} ~ {dates[-1] if dates else None} | missing: {n - len(dates)}")

fam = set()
for r in rows:
    m = get(r, "families", "simple_family", "members") or []
    key = frozenset(x.get("lens_id") for x in m if x.get("lens_id"))
    fam.add(key or r.get("lens_id"))
print(f"simple families: {len(fam)}")

print("\n[field coverage]")
for name, fn in fields.items():
    c = sum(1 for r in rows if fn(r))
    print(f"  {name:20s} {c:6d}  {c / n:6.1%}")

print("\n[by jurisdiction: share with field / with English-tagged text]")
print(f"  {'code':5s} {'n':>5s} {'title_en':>9s} {'abs':>6s} {'abs_en':>7s} {'claim':>6s} {'claim_en':>9s}")
for j, c in Counter(r.get("jurisdiction") for r in rows).most_common():
    g = [r for r in rows if r.get("jurisdiction") == j]
    pct = lambda cond: f"{sum(map(cond, g)) / c:.0%}"
    print(f"  {str(j):5s} {c:5d} "
          f"{pct(lambda r: 'en' in langs(get(r, 'biblio', 'invention_title'))):>9s} "
          f"{pct(lambda r: bool(r.get('abstract'))):>6s} "
          f"{pct(lambda r: 'en' in langs(r.get('abstract'))):>7s} "
          f"{pct(lambda r: bool(r.get('claims'))):>6s} "
          f"{pct(lambda r: 'en' in langs(r.get('claims'))):>9s}")

print("\n[top-level keys]", sorted({k for r in rows for k in r}))
print("[biblio keys]   ", sorted({k for r in rows for k in (r.get('biblio') or {})}))
