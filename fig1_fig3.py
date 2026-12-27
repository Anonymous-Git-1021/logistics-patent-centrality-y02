import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.ticker import NullLocator
plt.rcParams.update({"font.family":["Liberation Sans","DejaVu Sans"],"pdf.fonttype":42})
def save(f,n):
    for e in ("png","pdf"): f.savefig(f"figures/{n}.{e}",dpi=600,bbox_inches="tight")

# Figure 1
fig,ax=plt.subplots(figsize=(7.2,6.2)); ax.set_xlim(0,100); ax.set_ylim(-2,100); ax.axis("off")
def box(x,y,w,t,h=10.5):
    ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle="round,pad=0,rounding_size=1",fill=False,lw=1.3))
    ax.text(x,y,t,ha="center",va="center",fontsize=9.5,linespacing=1.35)
def arr(a,b): ax.annotate("",xy=b,xytext=a,arrowprops=dict(arrowstyle="->",lw=1.3,shrinkA=0,shrinkB=0))
box(50,93,58,"Lens.org patent documents, 2012–2021\nn = 57,121")
box(50,77,58,"Simple patent families\nn = 45,390")
box(50,61,58,"Families with English title and abstract\nn = 45,208")
box(23,42,42,"LDA topics\n(k = 12)")
box(77,42,42,"Main citation network\nn = 27,894; links = 79,060\nCommunities and centrality",13)
box(77,23,42,"Families with CPC information\nn = 21,935")
box(50,5,86,"Logistic regression: centrality and Y02 tagging\n(topic, filing year and China-only filing as controls)")
for a,b in [((50,87.75),(50,82.25)),((50,71.75),(50,66.25)),((38,55.75),(23,47.25)),
            ((62,55.75),(77,48.5)),((77,35.5),(77,28.25)),((23,36.75),(34,10.25)),((77,17.75),(66,10.25))]:
    arr(a,b)
save(fig,"Fig1_design"); plt.close(fig)

# Figure 3 (values from Table 5)
labels=["Citation (main)","US-inclusive","Excluding China-only","Bibliographic coupling"]
A={"PageRank":[(.99,.83,1.17),(1.83,1.23,2.72),(1.31,.93,1.83),(.76,.64,.91)],
   "Betweenness":[(1.04,.88,1.22),(1.23,.79,1.92),(.91,.63,1.33),(.87,.73,1.03)]}
B={"PageRank":[(1.27,.99,1.63),(1.99,1.19,3.33),(1.65,1.07,2.55),(.80,.60,1.07)],
   "Betweenness":[(.77,.57,1.03),(.98,.50,1.90),(.67,.37,1.22),(.85,.64,1.12)]}
fig,axs=plt.subplots(1,2,figsize=(7.4,3.6),sharey=True)
for ax,d,t in zip(axs,(A,B),("(a) All Y02","(b) Without Y02P90")):
    for name,c,m,off in (("PageRank","#0072B2","o",-.14),("Betweenness","#D55E00","s",.14)):
        v=d[name]
        ax.errorbar([a[0] for a in v],[i+off for i in range(4)],
            xerr=[[a[0]-a[1] for a in v],[a[2]-a[0] for a in v]],fmt=m,color=c,capsize=3,lw=1.5,ms=6,label=name)
    ax.axvline(1,color="#666",ls="--",lw=1)
    ax.set_xscale("log"); ax.set_xlim(.34,3.7)
    ax.set_xticks([.5,1,2,3],["0.5","1","2","3"]); ax.xaxis.set_minor_locator(NullLocator())
    ax.set_title(t,loc="left",fontsize=10); ax.tick_params(labelsize=9)
    ax.spines[["top","right"]].set_visible(False)
axs[0].set_yticks(range(4),labels); axs[0].set_ylim(3.5,-.5)
fig.subplots_adjust(bottom=.25,wspace=.1)
fig.text(.52,.13,"Odds ratio (95% CI, log scale)",ha="center",fontsize=9.5)
fig.legend(*axs[0].get_legend_handles_labels(),loc="lower center",bbox_to_anchor=(.52,0),ncol=2,frameon=False,fontsize=9.5)
save(fig,"Fig3_centrality_Y02")
