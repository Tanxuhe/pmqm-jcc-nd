"""Display uncensored scaling and the twelve paired comparisons against Mix."""
import argparse
from pathlib import Path
import csv
from statistics import geometric_mean,median
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("tables",type=Path)
p.add_argument("output",type=Path)
a=p.parse_args()
def rows(name):
    with (a.tables/name).open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))
s1=[r for r in rows("s1_core_scaling.csv") if r["threads"]=="1" and r["S4"]]
s2=[r for r in rows("s2_param_robustness.csv") if r["arm"]=="pmqm"]
s2.sort(key=lambda r:(r["instance"].split("_S")[0],[(.05,.5),(.2,.5),(.1,0),(.1,.8)].index((float(r["alpha"]),float(r["rho"])))))
ratio=[float(r["pmqm_vs_mix_ratio"]) for r in s2]
ink,teal,orange,gray,blue="#15384a","#007d73","#bd581c","#506777","#4466a1"
plt.rcParams.update({"font.size":10,"axes.spines.top":False,"axes.spines.right":False,
   "axes.spines.left":False,"axes.spines.bottom":False,"text.color":ink,"xtick.color":gray,
   "ytick.color":ink,"axes.labelcolor":gray,"svg.fonttype":"path","svg.hashsalt":"pmqm-v2"})
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.8),gridspec_kw={"width_ratios":[1.02,1]})
fig.subplots_adjust(left=.135,right=.966,top=.79,bottom=.21,wspace=.58)
for x in (ax,bx):
    x.tick_params(length=0,pad=6)
    x.grid(axis="x",color="#e2eaee")
    x.axvline(1,color=ink,ls=":",lw=1.2)
    x.set_axisbelow(True)
for j,r in enumerate(s1):
    v,w=float(r["S2"]),float(r["S4"])
    ax.plot([v,w],[j,j],color="#b5ccd3",lw=2)
    for f,c,m,lab in [(v,blue,"o","2 cores"),(w,teal,"D","4 cores")]:
        ax.scatter(f,j,color=c,s=37,marker=m,zorder=3,label=lab if j==0 else None)
        ax.text(f,j+(-.24 if c==blue else .24),f"{f:.2f}",ha="center",va="center",color=c,size=9,bbox=dict(facecolor="white",edgecolor="none",pad=0.7))
ax.set(yticks=range(len(s1)),yticklabels=[r["instance"].replace("_S","  S") for r in s1],
       xlim=(.5,4.8),ylim=(len(s1)-.25,-.65),xticks=[1,2,3,4],xlabel="Wall-clock speedup over one core")
ax.legend(frameon=False,ncol=2,loc="lower right",handletextpad=.3,columnspacing=1.1)
for j,v in enumerate(ratio):
    c=teal if v>=1 else orange
    bx.plot([1,v],[j,j],color=c,lw=2)
    bx.scatter(v,j,color=c,s=28,zorder=3)
    bx.text(v+.045,j,f"{v:.2f}",va="center",color=c,size=9,bbox=dict(facecolor="white",edgecolor="none",pad=0.7))
for y in (3.5,7.5):bx.axhline(y,color="#d3e0e6",lw=.8)
bx.set(yticks=range(12),yticklabels=[(r["instance"].split("_S")[0] if j%4==0 else "")+f"   {float(r['alpha']):.2f}    {float(r['rho']):.2f}" for j,r in enumerate(s2)],
       xlim=(.72,2.19),ylim=(11.6,-.65),xticks=[.8,1,1.2,1.4,1.6,1.8,2],xlabel="(Mix seconds + 1) / (PMQM seconds + 1)")
fig.text(.034,.915,"A    Strong scaling",weight="bold",size=15)
fig.text(.034,.859,f"Five solved cases. Median speedups of {median(float(r['S2']) for r in s1):.2f}× and {median(float(r['S4']) for r in s1):.2f}×.",color=gray)
fig.text(.544,.915,"B    Sensitivity to risk and correlation",weight="bold",size=15)
fig.text(.544,.859,f"Geometric mean of paired ratios  {geometric_mean(ratio):.2f}×. Values above 1 favor PMQM.",color=gray)
for xpos,heading in ((.541,"Network"),(.588,"α"),(.628,"ρ")):
    fig.text(xpos,.81,heading,ha="center",size=9,weight="bold")
fig.text(.034,.048,"A excludes france S256, which reached the time limit on every core count.    B uses S = 256 and four cores.  ρ denotes latent Gaussian correlation.",color=gray,size=9)
a.output.mkdir(parents=True,exist_ok=True)
fig.savefig(a.output/"supplement.svg",metadata={"Date":None})
fig.savefig(a.output/"supplement.png",dpi=145)
