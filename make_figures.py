"""Manuscript figures. Run inside the analysis folder: python3 make_figures.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
                     "axes.spines.top": False, "axes.spines.right": False})
W = 174 / 25.4  # double-column width (inches)
BLUE, ORANGE, GREEN, GREY = "#0072B2", "#D55E00", "#009E73", "#666666"
os.makedirs("figures", exist_ok=True)

def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(f"figures/{name}.{ext}", dpi=600, bbox_inches="tight")
    plt.close(fig)
    print("saved", name)

def fig1():
    fig, ax = plt.subplots(figsize=(W, 4.2))
    ax.set(xlim=(0, 10), ylim=(0, 10)); ax.axis("off")
    def box(x, y, text, w=4.2):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - .55), w, 1.1, boxstyle="round,pad=0.05", fc="white", ec="black", lw=.8))
        ax.text(x, y, text, ha="center", va="center")
    def arrow(a, b):
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=.8))
    box(5, 9.3, "Lens.org patent documents, 2012–2021\nn = 57,121", 5)
    box(5, 7.4, "Simple patent families\nn = 45,390", 5)
    box(2.4, 5.3, "English title and abstract\nn = 45,208\nLDA topics (k = 12)")
    box(7.6, 5.3, "Main citation network\nn = 27,894; links = 79,060\nCommunities and centrality")
    box(7.6, 3.0, "Families with CPC information\nn = 21,935")
    box(5, .8, "Logistic regression: centrality and Y02 tagging\n(topic, filing year and China-only filing as controls)", 6.4)
    arrow((5, 8.7), (5, 8.0)); arrow((4, 6.8), (2.4, 5.95)); arrow((6, 6.8), (7.6, 5.95))
    arrow((7.6, 4.7), (7.6, 3.65)); arrow((7.6, 2.4), (6.2, 1.45)); arrow((2.4, 4.7), (4, 1.45))
    save(fig, "Fig1_design")

def fig2():
    prof = pd.read_csv("community_profile.csv"); prof = prof.rename(columns={prof.columns[0]: "community"}).set_index("community")
    lab = pd.read_csv("community_labels.csv").set_index("community")
    br = pd.read_csv("bridge_strength.csv").nlargest(10, "bridge")
    order = lab.assign(c=lab.index).sort_values(["process", "c"]).index.tolist()
    ang = np.pi / 2 - 2 * np.pi * np.arange(len(order)) / len(order)
    pos = {c: (np.cos(a), np.sin(a)) for c, a in zip(order, ang)}
    fig, (ax, key) = plt.subplots(1, 2, figsize=(W, 3.9), gridspec_kw={"width_ratios": [1.15, 1]})
    lo, hi = br.bridge.min(), br.bridge.max()
    for r in br.itertuples():
        t = (r.bridge - lo) / max(hi - lo, 1e-9)
        ax.annotate("", xy=pos[r.j], xytext=pos[r.i], zorder=1, arrowprops=dict(arrowstyle="-", color=str(.72 - .5 * t), lw=.6 + 3.4 * t, connectionstyle="arc3,rad=0.15"))
    cmap, norm = plt.cm.YlGn, plt.Normalize(0, prof["Y02_%"].max())
    for c in order:
        ax.scatter(*pos[c], s=prof.n[c] / prof.n.max() * 550, color=cmap(norm(prof["Y02_%"][c])), ec="black", lw=.7, zorder=2)
        ax.text(pos[c][0] * 1.3, pos[c][1] * 1.3, f"C{c}", ha="center", va="center", fontweight="bold")
    ax.set(xlim=(-1.4, 1.4), ylim=(-1.4, 1.4), aspect="equal"); ax.axis("off")
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=ax, orientation="horizontal", shrink=.6, pad=.02)
    cb.set_label("Y02-tagged share (%)")
    key.axis("off"); y = 1.0
    for process, g in lab.groupby("process"):
        key.text(0, y, process, fontweight="bold", va="top"); y -= .06
        for c, r in g.iterrows():
            key.text(0, y, f"C{c}  {r.label}", va="top", fontsize=7); y -= .052
        y -= .025
    save(fig, "Fig2_communities")

def fig3():
    d = pd.read_csv("coupling_results.csv")
    nets = [("citation", "Citation (main)"), ("incl_US", "US-inclusive"), ("no_CNonly", "Excluding China-only"),
            ("coupling", "Bibliographic coupling")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.9), sharey=True, sharex=True)
    for ax, outcome, title in zip(axes, ("y02", "y02_strict"), ("(a) All Y02", "(b) Without Y02P90")):
        for k, (net, _) in enumerate(nets):
            for x, off, col, mk, name in (("pr_top", -.14, BLUE, "o", "PageRank"), ("bt_top", .14, ORANGE, "s", "Betweenness")):
                r = d[(d.network == net) & (d.outcome == outcome) & (d.x == x)].iloc[0]
                ax.errorbar(r.OR, k + off, xerr=[[r.OR - r.lo], [r.hi - r.OR]], fmt=mk, ms=4, color=col, capsize=2,
                            lw=1, label=name if k == 0 else None)
        ax.axvline(1, color=GREY, ls="--", lw=.8); ax.set_xscale("log")
        ax.set_xticks([.5, 1, 2, 3], ["0.5", "1", "2", "3"]); ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=8); ax.set_xlabel("Odds ratio (95% CI, log scale)")
    axes[0].set_yticks(range(len(nets)), [n for _, n in nets]); axes[0].invert_yaxis()
    fig.legend(*axes[0].get_legend_handles_labels(), frameon=False, loc="lower center", bbox_to_anchor=(.5, -.08), ncol=2)
    save(fig, "Fig3_centrality_Y02")

def fig4():
    d = pd.read_csv("disruption.csv")
    fig, ax = plt.subplots(figsize=(W * .6, 2.9))
    for col, name, color, ls, mk in (("random_mean", "Random (mean of 50)", GREY, "--", "x"), ("pagerank", "PageRank", BLUE, "-", "o"),
                                     ("betweenness", "Betweenness", ORANGE, "-", "s"), ("degree", "Degree", GREEN, "-.", "^")):
        ax.plot([0, *d["removed_%"]], [1, *d[col]], color=color, ls=ls, marker=mk, ms=3.5, lw=1.2, label=name)
    ax.set(xlabel="Families removed (%)", ylabel="Largest component\n(relative to intact network)", ylim=(.4, 1.02))
    ax.legend(frameon=False)
    save(fig, "Fig4_disruption")

def figS1():
    d = pd.read_csv("robustness_final.csv")
    fig, axes = plt.subplots(2, 1, figsize=(W, 5), sharex=True)
    for ax, outcome, title in zip(axes, ("y02", "y02_strict"), ("(a) All Y02", "(b) Without Y02P90")):
        g = d[d.outcome == outcome].sort_values("OR").reset_index(drop=True)
        for i, r in g.iterrows():
            color = ORANGE if r.p < .05 else GREY
            ax.plot([i, i], [r.lo, r.hi], color=color, lw=1)
            ax.plot(i, r.OR, "o", ms=3, color=color, mfc=color if r.p < .05 else "white")
        ax.axhline(1, color="black", ls="--", lw=.7); ax.set_yscale("log")
        ax.set_yticks([.5, 1, 2, 3], ["0.5", "1", "2", "3"]); ax.minorticks_off()
        ax.set_ylabel("Odds ratio"); ax.set_title(title, loc="left", fontsize=8)
    axes[1].set_xlabel("Specifications, ordered by odds ratio (orange: unadjusted p < 0.05)"); axes[1].set_xticks([])
    save(fig, "FigS1_specification_curve")

def figS2():
    d = pd.read_csv("topic_k.csv")
    fig, axes = plt.subplots(1, 2, figsize=(W, 2.4))
    axes[0].errorbar(d.k, d.c_v_mean, yerr=d.c_v_sd, fmt="-o", ms=3, color=BLUE, capsize=2)
    axes[1].plot(d.k, d.stability, "-s", ms=3, color=ORANGE)
    for ax, lab, title in zip(axes, ("Coherence (c_v), mean ± SD", "Stability (mean Jaccard)"), ("(a)", "(b)")):
        ax.axvline(12, color=GREY, ls="--", lw=.8); ax.set(xlabel="Number of topics (k)", ylabel=lab); ax.set_title(title, loc="left", fontsize=8)
    fig.tight_layout(); save(fig, "FigS2_topic_number")

def figS3():
    y = pd.read_csv("community_year_counts.csv", index_col=0)
    fig, axes = plt.subplots(3, 4, figsize=(W, 4.6), sharex=True, sharey=True)
    for ax, (c, row) in zip(axes.flat, y.iterrows()):
        ax.plot(y.columns.astype(int), row.values, color=BLUE, lw=1.2)
        ax.set_title(f"C{c}", loc="left", fontsize=8); ax.set_xticks([2012, 2015, 2018, 2021])
        ax.tick_params(axis="x", labelrotation=45)
    fig.supylabel("Patent families", fontsize=8); fig.supxlabel("Filing year", fontsize=8); fig.tight_layout()
    save(fig, "FigS3_annual_counts")

for f in (fig1, fig2, fig3, fig4, figS1, figS2, figS3):
    try:
        f()
    except FileNotFoundError as e:
        print(f"skipped {f.__name__}: missing {e.filename}")
