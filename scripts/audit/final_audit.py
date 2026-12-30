"""Recompute all tables from archived PMQM job records; use Python 3.10+ on the study machine."""
from pathlib import Path
import json, csv, hashlib, math, os
from collections import Counter, defaultdict
from statistics import mean, median, geometric_mean as gm
from functools import lru_cache
from datetime import datetime as dt

import sys
from pathlib import PureWindowsPath
if not __debug__:
    raise RuntimeError("Audit requires Python assertions")
pack=Path(sys.argv[1]).resolve()
dest=Path(sys.argv[2]).resolve()
if dest==pack or pack in dest.parents:
    raise ValueError("Choose a separate output directory")
dest.mkdir(parents=True,exist_ok=True)
base=pack/"core_844_runs"
inputs={p.name:p for p in (pack/"instances").rglob("*.jcc")}
os.chdir(base)
def read(p):return json.loads(Path(p).read_text(encoding="utf-8-sig"))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def export(name,rows):
    with open(dest/name,"w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
m=read("manifest.json")
s=read("status.json")
v1=read("launcher-v1/manifest.json")
assert m['jobs']==v1['jobs'] and m['solver_sha256']==v1['solver_sha256'] and m['cplex_sha256']==v1['cplex_sha256']
print("Launcher changes", [k for k in v1["source"] if m['source'][k]!=v1['source'][k]])
for ver,path in [(v1,Path('launcher-v1/source')),(m,Path('source'))]:
    for f,h in ver['source'].items():assert sha(path/PureWindowsPath(f).as_posix())==h, f
assert len(m['jobs'])==s['completed']==s['planned']==844 and s['state']=='finished'
assert sorted(j['key'] for j in m['jobs'])==sorted(x.parent.name for x in Path('jobs').glob('*/record.json'))
assert m["solver_sha256"]==read(pack/"MANIFEST_SHA256.json")["solver_sha256"]
@lru_cache(None)
def data(path):
    p=inputs[PureWindowsPath(path).name]
    with p.open() as f:
        _,name,n,a,k,S,al,_=f.readline().split()
        f.readline()
        costs=[float(f.readline().split()[2]) for _ in range(int(a))]
    return name,int(S),math.floor(float(al)*int(S)+1e-12),costs,sha(p)
R=defaultdict(dict)
U=defaultdict(lambda:math.inf)
rows=[]
flags=0
for j in m['jobs']:
    k=j['key']; folder=Path("jobs")/k
    r=read(folder/'record.json')
    assert all(r[f]==val for f,val in j.items()) and m['solver_sha256']==r['binary'],k
    d=folder/f"attempt{r['attempt']}"; i=j['instance']; arm=j['arm']
    name,S,budget,costs,h=data(j['path'])
    assert j["input_hash"]==h and i not in R[arm]
    cmd=r['cmd']
    assert PureWindowsPath(cmd[0]).name=="jcc_solver.exe" and cmd[1:-4]==["--input",j["path"],*j["args"]]
    assert cmd[-4::2]==["--json-out","--dump-sol"]
    for arg,leaf in zip(cmd[-3::2],("result.json","design.json")):
        assert PureWindowsPath(arg).parts[-4:]==(*d.parts,leaf)
    config=dict(zip(j['args'][::2],j['args'][1::2]))
    assert config['--threads']=='4' and int(config['--timelimit'])==j['limit']==(90 if j['phase']=='gate' else 900)
    q=r.get('solver',{});v=r.get('verified',{})
    assert (d/'result.json').exists()==bool(q) and (d/'design.json').exists()==bool(v)
    if q:
        assert q==read(d/'result.json') and q['method']==config['--method'] and q['instance']==name and q['cplex_version']=='22.2.0.0'
        assert bool(v)==q['has_incumbent'] and bool(r.get('issue'))==bool(q['error'])
        assert q['reduce']==(-1 if arm.startswith('root') else 3 if arm in ('plain','enhanced','auto') else 1)
        flags+=b'0x55' in (d/'console.log').read_bytes()
    else:assert r['issue']=='external timeout'
    if v:
        z=read(d/'design.json')
        assert z['instance']==name and z['method']==q['method'] and len(z['y'])==len(costs) and len(z['z'])==S
        assert all(min(abs(x),abs(1-x))<=1e-6 for x in z['y']+z['z'])
        ub=sum(c*round(x) for c,x in zip(costs,z['y']))
        assert all(math.isclose(ub,x,abs_tol=1e-5,rel_tol=1e-9) for x in (q['incumbent'],z['objective'],v['cost']))
        assert v['checked']==S-sum(map(round,z['z']))>=S-budget and 0<=v['max_residual']<=1e-7
        U[i]=min(U[i],ub)
    row=dict(i=i,a=arm,status=q.get('status_code'),issue=r.get('issue',''),ub=v.get('cost'),lb=q.get('best_bound'),gap=q.get('gap_pct') if v else None,rawtime=q.get('total_time_s'),nodes=q.get('bc_nodes'),calls=q.get('flowmis_lp_calls'),rays=q.get('rays'),strong=q.get('metric_stronger'),fallback=q.get('fallback_cuts'),unresolved=q.get('unresolved'),checked=v.get('checked',0),res=v.get('max_residual',0),root=q.get('root_lp_base'),start=r['start'],end=r['end'])
    R[arm][i]=row
    rows.append(row)
for r in rows:
    i=r['i']
    if r['lb'] is not None and r['lb']>U[i]+1e-5+1e-9*abs(U[i]):r['issue']='bound conflict'
    if r['status']==101 and r['ub']>U[i]+1e-5 and not r['issue']:raise ValueError(i)
    r['ok']=r['status'] in (101,102) and not r['issue'] and r['ub'] is not None
    r['time']=min(900,r['rawtime']) if r['ok'] else 900
    if r['a'].startswith("root"):r['time']=None
export('final_audit.csv',rows)
print('Files',len(m['source']),data.cache_info(),flags,'start to finish',rows[0]['start'],rows[-1]['end'],dt.fromisoformat(rows[-1]['end'])-dt.fromisoformat(rows[0]['start']))
print('All statuses',Counter(r['status'] for r in rows),'designs',sum(r['ub'] is not None for r in rows),'checked',sum(r['checked'] for r in rows),'residual',max(r['res'] for r in rows))
print('Issues',[(r['i'],r['a'],r['status'],r['issue']) for r in rows if r['issue']])
print('OK 102 above best',[(r['i'],r['a'],r['ub'],U[r['i']]) for r in rows if r['ok'] and r['ub']>U[r['i']]+1e-5])
main=m['main']; p=R['pmqm']
short=[i for i in main if i in R['plain']]
abl=[i for i in main if i in R['two']]
def sgm(vals,shift=1):return gm(x+shift for x in vals)-shift
def stats(a,ids):
    allr=[R[a][i] for i in ids];g=[r for r in allr if not r['issue']]
    gaps=[r['gap'] for r in g if r['gap'] is not None]
    return dict(arm=a,N=len(allr),excluded=len(allr)-len(g),opt101=sum(x['status']==101 for x in g),opt102=sum(x['status']==102 for x in g),solved=sum(r['ok'] for r in g),sgm=sgm(r['time'] for r in g),sgm_all=sgm(r['time'] for r in allr),gap=mean(gaps) if gaps else None,gapN=len(gaps),nodes=sgm((r['nodes'] for r in g),10),calls=mean(r['calls'] for r in g),fallback=sum(r['fallback'] for r in g),unresolved=sum(r['unresolved'] for r in g),rays=sum(r['rays'] for r in g),strong=sum(r['strong'] for r in g),checked=sum(r['checked'] for r in g),res=max(r['res'] for r in g))
def outcome(a,b):
    if a['ok']!=b['ok']:return 'W' if a['ok'] else 'L'
    if a['ok']:
        x,y=a['time'],b['time']
        if abs(x-y)<max(.1,.05*max(x,y)):return 'T'
    else:
        x,y=a['gap'],b['gap']
        if x==y:return 'T'
        if x is None or y is None:return 'L' if x is None else 'W'
        if abs(x-y)<.5:return 'T'
    return 'W' if x<y else 'L'
def pair(arm,ids,first='pmqm'):
    a=R[first];b=R[arm]
    valid=[i for i in ids if not a[i]['issue'] and not b[i]['issue']]
    both=[i for i in valid if a[i]['ok'] and b[i]['ok']]
    neither=[i for i in valid if not a[i]['ok'] and not b[i]['ok']]
    gp=[i for i in valid if a[i]['gap'] is not None and b[i]['gap'] is not None]
    w=Counter(outcome(a[i],b[i]) for i in valid)
    def speed(z):
        return gm((1+b[i]['time'])/(1+a[i]['time']) for i in z) if z else None
    return dict(method=first,baseline=arm,n=len(valid),W=w['W'],T=w['T'],L=w['L'],speed=speed(valid),speed_all=speed(ids),common=len(both),speed_common=speed(both),unresolved_both=len(neither),better_lb=sum(a[i]['lb']>b[i]['lb']+1e-5 for i in neither),gapN=len(gp),p_gap=mean(a[i]['gap'] for i in gp),b_gap=mean(b[i]['gap'] for i in gp),max_common_cost_diff=max((abs(a[i]['ub']-b[i]['ub']) for i in both),default=None))
def group(i):return i.rsplit('_S',1)[0]
groups=defaultdict(list)
for j in m['jobs']:
    if j['arm']=='pmqm' and j['instance'] in main:groups[Path(j['path']).parent.name].append(j['instance'])
tables=[]; pairs=[]
for label,sel,arms in [('main',main,'pmqm mix batch first'),('DEF',short,'pmqm mix batch first plain enhanced auto'),('ablation',abl,'pmqm two single mix raw_prefix metric metric_trunc'),('proof',list(filter(lambda i:i in main,R['strict'])),'pmqm strict mix'),*((k,v,'pmqm mix first batch') for k,v in groups.items())]:
    for arm in arms.split():
        t=dict(scope=label,**stats(arm,sel));tables.append(t)
        print(label,arm,'counts',Counter(R[arm][i]['status'] for i in sel),'solved sgm allsgm gap n nodes calls fallback strong rays',*[round(t[k],4) if t[k] is not None else '-' for k in ('solved','sgm','sgm_all','gap','gapN','nodes','calls','fallback','strong','rays')])
        if arm!='pmqm':
            x=dict(scope=label,**pair(arm,sel));pairs.append(x)
            if label in ('main','DEF') or arm in ('mix','single','two'):print('  ',*[round(v,4) if isinstance(v,float) else v for v in list(x.values())[3:]])
export('final_tables.csv',tables)
export('final_pairs.csv',pairs)
print('batch vs first',pair('first',main,'batch'))
valid=[i for i in main if not R['mix'][i]['issue']]
print('pmqm only vs mix',[i for i in valid if p[i]['ok'] and not R['mix'][i]['ok']])
print('losses',[i for i in valid if outcome(p[i],R['mix'][i])=='L'])
print('strict overlap',[i for i in main if not p[i]['ok']])
for arm in ('single','two'):
    print('without r06',pair(arm,[i for i in abl if not i.startswith('r06')]))
for key in ['pmqm','mix','batch','first','auto','plain','enhanced']:
    print('status clean',key,Counter(R[key][i]['status'] for i in main if i in R[key] and not R[key][i]['issue']))
net=defaultdict(list)
for i in valid:net[group(i)].append(i)
z=[dict(instance=k,**pair('mix',v)) for k,v in sorted(net.items())]
export('final_groups.csv',z)
print('base group',len(z),gm(u['speed'] for u in z),sum(u['speed']>1 for u in z))
loo=[pair('mix',[i for i in valid if group(i)!=k])['speed'] for k in net]
print('leave out:',min(loo),max(loo))
print('excluding r13.7 and geant',pair('mix',[i for i in valid if group(i) not in ('r13_7','geant')]))
print('common gap 2 DEF',pair('enhanced',short,'plain'))
for code in ('10','01','11'):
    for basecode in ('00','01','10') if code=='11' else ['00']:
        vals=[100*(R['root'+code][i]['root']/R['root'+basecode][i]['root']-1) for i in main]
        print('ROOT',code,basecode,mean(vals),median(vals),sum(x>1e-5 for x in vals))
print('pmqm check',stats('pmqm',main))
print('pmqm/auto common short',stats('pmqm',[i for i in short if not R['auto'][i]['issue']]))
print('extra cases')
for i in ['polska_S10','abilene_S2000']:
    print(i,[(a,r[i]['ub'],r[i]['status'],r[i]['rawtime']) for a,r in R.items() if i in r])
for i in abl:
    print(i,[(a,round(R[a][i]['rawtime'],2),round(R[a][i]['gap'],4)) for a in ('single','two','pmqm')])
