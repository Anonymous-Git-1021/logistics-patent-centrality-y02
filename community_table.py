import os
import pandas as pd

LABELS = [
 (1, "Logistics Management and Express Distribution Platforms", "Order and information management"),
 (2, "Automated Warehousing and Order Fulfillment", "Storage and picking"),
 (3, "IoT-Enabled Warehouse Management", "Storage and picking"),
 (4, "Online Purchasing and Parcel Shipping Services", "Order and information management"),
 (5, "E-Commerce Supply Chain Platforms", "Order and information management"),
 (6, "Distribution Optimization and Order Allocation", "Transport and last-mile delivery"),
 (7, "Stereoscopic Warehouse Equipment", "Storage and picking"),
 (8, "Autonomous and Drone Delivery", "Transport and last-mile delivery"),
 (9, "Automated Sorting and Loading", "Sorting and handling"),
 (10, "Supply Chain Traceability and Blockchain", "Order and information management"),
 (11, "Delivery Tracking and Cargo Handling Management (mixed)", "Order and information management"),
 (12, "Urban Distribution and Transfer Systems (mixed)", "Sorting and handling"),
]
if not os.path.exists("community_labels.csv"):
    pd.DataFrame(LABELS, columns=["community", "label", "process"]).to_csv("community_labels.csv", index=False)
lab = pd.read_csv("community_labels.csv")
prof = pd.read_csv("community_profile.csv")
prof = prof.rename(columns={prof.columns[0]: "community"})
if set(prof.community) != set(lab.community):
    raise SystemExit("community numbers differ between labels and profile")
terms = pd.read_csv("community_terms.csv")
reps = pd.read_csv("community_representatives.csv")
t = lab.merge(prof[["community", "n", "share_%", "CAGR_%", "PR_top10_%", "BT_top10_%", "Y02_%"]], on="community")
t["key_terms"] = t.community.map(terms[terms["rank"] <= 6].groupby("community").term.agg(", ".join))
t["representative_patents"] = t.community.map(reps.groupby("community").publication.apply(lambda s: "; ".join(s.head(3))))
t.round(1).to_csv("table2_communities.csv", index=False, encoding="utf-8-sig")
fw = pd.read_csv("family_framework.csv", dtype={"family_id": str})
years = fw.pivot_table(index="community", columns="year", values="family_id", aggfunc="count", fill_value=0)
years.index = years.index.astype(int)
years.to_csv("community_year_counts.csv")
print(t.round(1).to_string(index=False))
print("\n=== annual counts\n" + years.to_string())
