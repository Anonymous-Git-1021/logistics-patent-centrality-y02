import csv, json
from collections import Counter

fam = {}
with open("families.jsonl", encoding="utf-8") as f:
    for line in f:
        d = json.loads(line)
        fam[d["family_id"]] = d

parent = {k: k for k in fam}
def find(x):
    while parent[x] != x:
        parent[x] = parent[parent[x]]
        x = parent[x]
    return x

linked = set()
with open("internal_citations.csv", encoding="utf-8") as f:
    for r in csv.DictReader(f):
        a, b = r["citing_family"], r["cited_family"]
        linked.update((a, b))
        parent[find(a)] = find(b)

size = Counter(find(k) for k in linked)
giant = size.most_common(1)[0][0] if size else None
in_giant = {k for k in linked if find(k) == giant}
print(f"linked: {len(linked)} | largest component: {len(in_giant)} ({len(in_giant)/len(fam):.1%} of all)")

def group(d):
    j = set(d["jurisdictions"])
    if "US" in j:
        return "includes US"
    if j == {"CN"}:
        return "CN only"
    return "other"

def table(title, key):
    total, hit, big = Counter(), Counter(), Counter()
    for k, d in fam.items():
        g = key(d)
        total[g] += 1
        hit[g] += k in linked
        big[g] += k in in_giant
    print(f"\n{title:14s} {'n':>6s} {'linked':>7s} {'largest':>8s}")
    for g in sorted(total):
        print(f"{g:14s} {total[g]:6d} {hit[g]/total[g]:7.1%} {big[g]/total[g]:8.1%}")

table("jurisdiction", group)
table("filing year", lambda d: d["filing_date"][:4])
