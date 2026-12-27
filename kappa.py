import csv, math, os, sys

COL = "relevant(1/0)"

def read(path):
    for enc in ("utf-8-sig", "cp949"):
        try:
            with open(path, encoding=enc, newline="") as f:
                return list(csv.DictReader(f))
        except UnicodeDecodeError:
            continue
    sys.exit(f"Cannot decode {path}")

def labels(path):
    rows, out, bad = read(path), {}, []
    for r in rows:
        v = (r.get(COL) or "").strip().replace(".0", "")
        if v in ("0", "1"):
            out[r["family_id"]] = int(v)
        else:
            bad.append(r.get("family_id"))
    if bad:
        sys.exit(f"{path}: {len(bad)} blank or invalid values, e.g. {bad[:5]}")
    if len(out) != len(rows):
        sys.exit(f"{path}: duplicated family_id")
    return out, {r["family_id"]: r for r in rows}

def wilson(k, n, z=1.96):
    p = k / n
    den = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return mid - half, mid + half

a, info = labels("precision_rater1_filled.csv")
b, info_b = labels("precision_rater2_filled.csv")
if set(a) != set(b):
    sys.exit("family_id sets differ between the two files")

ids = list(info)
n = len(ids)
po = sum(a[i] == b[i] for i in ids) / n
p1, p2 = sum(a.values()) / n, sum(b.values()) / n
pe = p1 * p2 + (1 - p1) * (1 - p2)
kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
diff = [i for i in ids if a[i] != b[i]]
print(f"n={n} | rater1 relevant={p1:.1%} | rater2 relevant={p2:.1%}")
print(f"agreement={po:.1%} | Cohen's kappa={kappa:.3f} | disagreements={len(diff)}")

final = {i: a[i] for i in ids if a[i] == b[i]}
if diff and not os.path.exists("disagreements.csv"):
    with open("disagreements.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow(["family_id", "title", "abstract", "rater1", "rater2", "note1", "note2", "final(1/0)"])
        for i in diff:
            w.writerow([i, info[i]["title"], info[i]["abstract"], a[i], b[i],
                        info[i].get("note", ""), info_b[i].get("note", ""), ""])
if diff:
    for r in read("disagreements.csv"):
        v = (r.get("final(1/0)") or "").strip().replace(".0", "")
        if v in ("0", "1") and r["family_id"] in diff:
            final[r["family_id"]] = int(v)

if len(final) == n:
    k = sum(final.values())
    lo, hi = wilson(k, n)
    print(f"final precision={k}/{n} = {k/n:.1%} (95% CI {lo:.1%}-{hi:.1%})")
else:
    print(f"-> resolve {n - len(final)} items in disagreements.csv (final column), then run again")
