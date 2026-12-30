"""Plot the final campaign and calculate additional matched comparisons from final_audit.csv."""
from pathlib import Path
import csv, json, math, statistics as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

import sys
from pathlib import PureWindowsPath
pack=Path(sys.argv[1]).resolve()
root=Path(sys.argv[2]).resolve()
if root==pack or pack in root.parents:
    raise ValueError("Choose a separate output directory")
inputs={p.name:p for p in (pack/"instances").rglob("*.jcc")}
m=json.loads((pack/'core_844_runs/manifest.json').read_text())
with (root/'final_audit.csv').open(encoding='utf-8-sig') as f:
    R={(r['i'],r['a']):r for r in csv.DictReader(f)}
main=m['main']
P='pmqm'
M='mix'
def t(i,a):return float(R[i,a]['time'])
def gap(i,a):return float(R[i,a]['gap'])
def ok(i,a):return R[i,a]['ok']=='True'
def matched(a,b):return [i for i in main if (i,b) in R and (i,a) in R and not R[i,b]['issue'] and not R[i,a]['issue']]
log=np.log1p
pairs=matched(P,M)
hard=[i for i in pairs if not ok(i,M) and not ok(i,P)]
hard.sort(key=lambda i:gap(i,P)-gap(i,M))
def speed(ids,a,b):return st.geometric_mean((1+t(i,b))/(1+t(i,a)) for i in ids)
for a,b in [(P,M),('batch','first'),(P,'auto'),(P,'batch'),(P,'first')]:
    ids=matched(a,b)
    print(a,b,len(ids),'paired time ratio',speed(ids,a,b))
    for x in (a,b):
        print(x,'nopt',sum(ok(i,x) for i in ids),'sgm',st.geometric_mean(1+t(i,x) for i in ids)-1,'sgm nodes',st.geometric_mean(float(R[i,x]['nodes'])+10 for i in ids)-10,'mean LP',st.mean(float(R[i,x]['calls']) for i in ids))
for a in (P,M,'batch','first'):
    print(a,[sum(ok(i,a) and t(i,a)<=lim for i in main) for lim in (1,10,30,60,120,300,900)])
for a,b in [('raw_prefix',M),('metric','raw_prefix'),('metric_trunc','metric'),(P,'metric_trunc')]:
    print(a,b,speed(matched(a,b),a,b))
print('hard paired',[(i,round(gap(i,P),3),round(gap(i,M),3)) for i in hard])
print('common unsolved average',*[st.mean(gap(i,x) for i in hard) for x in (P,M)])
print('hard bound winners',sum(float(R[i,P]['lb'])>float(R[i,M]['lb']) for i in hard),'cheaper',sum(float(R[i,P]['ub'])<float(R[i,M]['ub']) for i in hard))
for prefix in ['geant','france','c']:
    print(prefix,*[st.mean(gap(i,x) for i in hard if i.startswith(prefix)) for x in (P,M)])
print('gates',[(i,len([k for k in R if k[0]==i]),set((R[k]['ub'],R[k]['status'])for k in R if k[0]==i)) for i in ('threshold','integer_units','r04_7_S32')])
for a in (P,M):
    print('main 102 grid check',a)
    for i in main:
        if R[i,a]['status']!='102':continue
        inp=inputs[PureWindowsPath(next(j['path'] for j in m['jobs'] if j['instance']==i)).name]
        ls=inp.read_text().splitlines()
        c=[float(l.split()[2]) for l in ls[2:2+int(ls[0].split()[3])]]
        g=math.gcd(*map(int,c)) if all(v.is_integer() for v in c) else 0
        if g>float(R[i,a]['ub'])-float(R[i,a]['lb'])+1e-5:print(i,g)
print('hard elapsed PMQM',sum(float(R[i,P]['rawtime']) for i in main if not ok(i,P))/sum(float(R[i,P]['rawtime']) for i in main))
for i in main:
    if ok(i,P) and not ok(i,M) and i in pairs:
        print('increment',i,R[i,M]['lb'],R[i,M]['ub'],R[i,P]['lb'])
# 30 groups by base instance name, with all scenario sizes of the same base kept together.
def base(i):return i.rsplit('_S',1)[0]
def ratio(i):return math.log((1+t(i,M))/(1+t(i,P)))
groups=sorted(set(map(base,pairs)))
sums=np.array([sum(ratio(i) for i in pairs if base(i)==g) for g in groups])
sizes=np.array([sum(base(i)==g for i in pairs) for g in groups])
idx=np.random.default_rng(20261229).integers(len(groups),size=(20000,len(groups)))
boot=np.exp(sums[idx].sum(axis=1)/sizes[idx].sum(axis=1))
print('cluster bootstrap diagnostic',np.quantile(boot,[.025,.5,.975]))
for s in (0,.1,1,10):
    print('shift',s,st.geometric_mean((s+t(i,M))/(s+t(i,P)) for i in pairs))
families={f.name for f in fm.fontManager.ttflist}
for family in ("Microsoft YaHei","Noto Sans CJK SC","SimHei","PingFang SC"):
    if family in families:
        plt.rcParams["font.family"]=family
        break
plt.rcParams.update({'font.size':10.5,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.spines.bottom':False,'text.color':'#172f41','xtick.color':'#425b6a','ytick.color':'#425b6a','axes.labelcolor':'#425b6a','axes.unicode_minus':False,'svg.fonttype':'path'})
fig,(ax,bx)=plt.subplots(1,2,figsize=(13,5.35),gridspec_kw={'width_ratios':[1.13,1]})
fig.subplots_adjust(left=.065,right=.960,top=.77,bottom=.2,wspace=.43)
colors=['#007c70','#d76924','#4267a1','#84679a']
for j,(a,label,ls) in enumerate([(P,'PMQM','-'),(M,'FlowMIS+Mix','--'),('batch','批量割','-.'),('first','首割早返',':')]):
    times=sorted(t(i,a) for i in main if ok(i,a))
    ax.step(log([0]+times+[900]),[0]+list(range(1,len(times)+1))+[len(times)],where='post',color=colors[j],lw=2.2,ls=ls,label=f'{label}  {len(times)}/80')
    ax.scatter(log(900),len(times),s=15,color=colors[j],clip_on=False)
ax.set(xlim=(0,log(900)),ylim=(-1,80),yticks=range(0,81,20),xlabel='求解时间（秒，横轴按 log(1+t) 缩放）')
ticks=[0,1,3,10,30,100,300,900]
ax.set_xticks(log(ticks),labels=ticks)
ax.grid(axis='y',color='#d9e4e8',lw=.8)
ax.legend(loc='lower right',frameon=False,fontsize=9.7)
for j,i in enumerate(hard):
    aa,bb=gap(i,P),gap(i,M)
    bx.plot([aa,bb],[j,j],color='#a6b4bf',lw=2,zorder=1)
    for k,x in enumerate((aa,bb)):
        bx.scatter(x,j,s=50,color=colors[k],marker=('o','D')[k],zorder=2,label=('PMQM','FlowMIS+Mix')[k] if j==0 else None)
bx.set_yticks(range(len(hard)),labels=[i.replace('_S','  S') for i in hard])
bx.set(xlim=(0,37),ylim=(8.7,-.65),xlabel='最终 Gap（%，越小越好）')
bx.set_xticks(range(0,36,5))
bx.grid(axis='x',color='#d9e4e8',lw=.8)
bx.legend(loc='lower right',frameon=False,fontsize=9.5)
for a in (ax,bx):a.tick_params(length=0,pad=5)
fig.text(.045,.909,'A   80 个主算例的累计达标数',weight='bold',size=15)
fig.text(.045,.842,'按求解器状态 101 和 102 计入，异常记录不计达标。',color='#536a79')
fig.text(.556,.909,'B   双方均未达标的 9 个有效配对',weight='bold',size=15)
fig.text(.556,.842,'PMQM 在 7 例中 Gap 更小，两个 france 实例例外。',color='#536a79')
fig.text(.045,.045,'同一求解器版本，4 线程，名义时限 900 秒。右图剔除 FlowMIS+Mix 未决的 france_S512。',color='#536a79',size=9.7)
fig.savefig(root/'comparison.png',dpi=155)
fig.savefig(root/'comparison.svg')
