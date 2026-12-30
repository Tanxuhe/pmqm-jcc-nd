"""Build S1/S2 tables and the S3 audit from raw job records without rerunning a solve."""
from pathlib import Path
from statistics import geometric_mean as gm, median
from collections import Counter,defaultdict
import argparse, csv, json, math, hashlib, re
from itertools import combinations

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(cond,context):
    if not cond:
        raise ValueError(context)
def csvout(dest, rows):
    with dest.open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def fmt(x,n=3):
    return "—" if x is None else f"{x:.{n}f}"
def table(head,rows):
    return "\n".join(["|"+head+"|","|"+"---|"*(1+head.count("|"))]+
                     ["|"+"|".join(str(x) if x is not None else "—" for x in row)+"|" for row in rows])
def outcome(a,b):
    if a["ok"]!=b["ok"]:
        return "W" if a["ok"] else "L"
    if a["ok"]:
        x,y=a["score_s"],b["score_s"]
        if abs(x-y)<max(.1,.05*max(x,y)):
            return "T"
    else:
        x,y=a["gap_pct"],b["gap_pct"]
        if x==y: return "T"
        if x is None or y is None: return "L" if x is None else "W"
        if abs(x-y)<.5: return "T"
    return "W" if x<y else "L"

def build(supp,core,data,out):
    out.mkdir(parents=True,exist_ok=True)
    meta=read(supp/"manifest.json")
    main=read(core/"manifest.json")
    binary=meta["solver_sha256"]
    check(sha(core/"manifest.json")==meta["core_manifest_sha256"] and
          main["solver_sha256"]==binary and main["cplex_sha256"]==meta["cplex_sha256"],"campaign mismatch")
    check(len(meta["jobs"])==read(supp/"status.json")["completed"]==50 and
          read(supp/"status.json")["state"]=="finished","wait for all runs")
    paths={p.name:p for p in data.rglob("*.jcc")}
    refs={j["key"]:j for j in main["jobs"]}
    def get(j,base,phase,threads):
        key=j["key"]
        f=base/"jobs"/key/"record.json"
        r=read(f)
        q=r.get("solver",{})
        v=r.get("verified",{})
        z=r.get("original_verified",{})
        d=f.parent/("attempt"+str(r["attempt"]))
        check(all(r[k]==val for k,val in j.items()) and r["binary"]==binary,key)
        if base==supp:
            check(r["post_sha256"]==binary and r["files"]=={x.name:sha(x) for x in d.iterdir() if x.is_file()},key)
        config=refs["abilene_S128__"+r["arm"]]["args"].copy()
        config[config.index("--threads")+1]=str(threads)
        check(r["args"]==config and r["limit"]==900 and r["cmd"][3:-4]==config,key)
        mask={1:1,2:5,4:85}[threads]
        log=(d/"console.log").read_text(errors="replace")
        if q:
            check(q==read(d/"result.json") and q["cplex_version"]=="22.2.0.0" and
                  re.search(f"mask 0x0*{mask:x} [(]threads={threads},",log),key)
        p=supp/"diag"/"abilene_S128_scaled.jcc" if phase=="S3a" else paths[r["instance"]+".jcc"]
        check(sha(p)==r["input_hash"],key)
        if phase=="S3a":
            check(sha(paths["abilene_S128.jcc"])==j["original_sha256"],key)
        if v:
            design=read(d/"design.json")
            lines=p.read_text().splitlines()
            _,name,_,a,k,s,al,_=lines[0].split()
            cost=sum(float(line.split()[2])*round(y) for line,y in zip(lines[2:2+int(a)],design["y"]))
            count=int(s)-sum(map(round,design["z"]))
            check(len(design["y"])==int(a) and len(design["z"])==int(s) and
                  all(min(abs(x),abs(x-1))<=1e-6 for x in design["y"]+design["z"]) and
                  name==design["instance"]==q["instance"] and design["method"]==q["method"] and
                  count>=int(s)-math.floor(float(al)*int(s)+1e-12) and
                  all(math.isclose(cost,x,abs_tol=1e-5,rel_tol=1e-9) for x in
                      (q["incumbent"],v["cost"],design["objective"])) and
                  all(w["checked"]==count and w["cost"]==cost and 0<=w["max_residual"]<=1e-7 for w in (v,z) if w),key)
        return dict(instance=r["instance"],arm=r["arm"],alpha=j.get("alpha"),rho=j.get("rho"),
                    threads=threads,mask=hex(mask),status=q.get("status_code"),time_s=q.get("total_time_s"),
                    bc_time_s=q.get("bc_time_s"),nodes=q.get("bc_nodes"),calls=q.get("flowmis_lp_calls"),
                    lb=q.get("best_bound"),ub=v.get("cost"),gap_pct=q.get("gap_pct") if v else None,
                    checked=v.get("checked",0),max_residual=v.get("max_residual"),original_checked=z.get("checked",0),
                    original_max_residual=z.get("max_residual"),issue=r.get("issue",""),input_sha256=r["input_hash"],
                    source=("core_844_runs/" if base==core else "supplement_runs/")+f.relative_to(base).as_posix(),
                    record_sha256=sha(f),solver_sha256=binary,phase=phase)
    new=[get(j,supp,j["phase"],j["threads"]) for j in meta["jobs"]]
    reused=[]
    for ref in meta["reused_4T"]:
        check(sha(core/ref["source"])==ref["sha256"],ref)
        reused.append(get(refs[ref["instance"]+"__pmqm"],core,"S1",4))
    rows=new+reused
    check(Counter(r["phase"] for r in rows)=={"S1":18,"S2":36,"S3a":2},"missing phase")
    best=defaultdict(lambda: math.inf)
    for r in rows:
        if r["ub"] is not None:
            best[r["instance"]]=min(best[r["instance"]],r["ub"])
    for i in [r["instance"] for r in reused]+["abilene_S128"]:
        key="abilene_S128_scaled" if i=="abilene_S128" else i
        for j in main["jobs"]:
            if j["instance"]==i:
                v=read(core/"jobs"/j["key"]/"record.json").get("verified",{})
                if v: best[key]=min(best[key],v["cost"])
    conflicts=[]
    for r in rows:
        b=best[r["instance"]]
        if r["lb"] is not None and r["lb"]>b+1e-5+1e-9*abs(b):
            conflicts.append(r["source"])
            r["issue"]=(r["issue"]+" bound conflict").strip()
        r["ok"]=r["status"] in (101,102) and not r["issue"] and r["ub"] is not None
        r["score_s"]=min(900,r["time_s"]) if r["ok"] else 900
    s1=sorted([r for r in rows if r["phase"]=="S1"],key=lambda r:(r["instance"],r["threads"]))
    s2=sorted([r for r in rows if r["phase"]=="S2"],key=lambda r:(r["instance"],["pmqm","mix","batch"].index(r["arm"])))
    s3=[r for r in new if r["phase"]=="S3a"]
    paired=[]
    for a,b,c in zip(s1[::3],s1[1::3],s1[2::3]):
        g=(a,b,c)
        check(len({r["input_sha256"] for r in g})==1 and [r["threads"] for r in g]==[1,2,4],a["instance"])
        complete=all(r["ok"] for r in g)
        for r in g:
            r["nodes_per_s"]=r["nodes"]/r["time_s"] if r["time_s"] else None
            r["bc_nodes_per_s"]=r["nodes"]/r["bc_time_s"] if r["bc_time_s"] else None
            r["throughput_ratio"]=r["nodes_per_s"]/a["nodes_per_s"] if r["nodes_per_s"] and a["nodes_per_s"] else None
            r["S2"]=a["time_s"]/b["time_s"] if complete else None
            r["S4"]=a["time_s"]/c["time_s"] if complete else None
        paired.append(g)
    complete=[g[0] for g in paired if g[0]["S2"] is not None]
    med2,med4=[median(r[k] for r in complete) if complete else None for k in ("S2","S4")]
    for r in s1:
        r["three_way_solved"]=r["S2"] is not None
        r["median_sample_size"]=len(complete)
        r["median_S2"]=med2
        r["median_S4"]=med4
    csvout(out/"s1_core_scaling.csv",s1)
    arms=("pmqm","mix","batch")
    groups={}
    for r in s2: groups.setdefault(r["instance"],{})[r["arm"]]=r
    check(len(groups)==12 and all(set(g)==set(arms) for g in groups.values()),"S2 coverage")
    common=equal=0
    for g in groups.values():
        check(len({r["input_sha256"] for r in g.values()})==1,"S2 input mismatch")
        ok=[r["ub"] for r in g.values() if r["ok"]]
        common+=len(ok)==3
        equal+=len(ok)==3 and len(set(ok))==1
        for r in g.values():
            r["same_accepted_cost"]=len(set(ok))==1 if len(ok)>1 else None
            r["all_three_accepted"]=len(ok)==3
    pairrows=[]
    for a,b in combinations(arms,2):
        valid=[(g[a],g[b]) for g in groups.values() if not g[a]["issue"] and not g[b]["issue"]]
        both=[(x,y) for x,y in valid if x["ok"] and y["ok"]]
        vals=[(1+y["score_s"])/(1+x["score_s"]) for x,y in valid]
        w=Counter(outcome(x,y) for x,y in valid)
        for g in groups.values():
            x,y=g[a],g[b]
            for r in g.values():
                r[a+"_vs_"+b]=outcome(x,y) if (x,y) in valid else None
                r[a+"_vs_"+b+"_ratio"]=(1+y["score_s"])/(1+x["score_s"]) if (x,y) in valid else None
        pairrows.append(dict(method=a,baseline=b,N=len(valid),W=w["W"],T=w["T"],L=w["L"],
                        speed=gm(vals) if vals else None,common=len(both),equal_cost=sum(x["ub"]==y["ub"] for x,y in both),
                        speed_common=gm((1+y["score_s"])/(1+x["score_s"]) for x,y in both) if both else None))
    csvout(out/"s2_param_robustness.csv",s2)
    csvout(out/"s2_pairs.csv",pairrows)
    csvout(out/"s3_scale.csv",s3)
    fr=get(refs["france_S512__mix"],core,"S3b",4)
    f=read(core/"jobs/france_S512__mix/record.json")
    auto=next(r for r in s3 if r["arm"]=="auto")
    recovered=auto["ub"]==15047 and auto["original_checked"]>0
    n1=[r for r in new if r["phase"]=="S1"]
    def stats(rs):
        return f"{sum(r['checked']>0 for r in rs)}/{len(rs)} 个设计通过，共 {sum(r['checked'] for r in rs)} 个活跃场景，最大残差 {max((r['max_residual'] or 0 for r in rs)):.3e}"
    report=["# v2.0 同版本补充实验", "",
            f"求解器 SHA-256 为 `{binary}`。50 项新运行从 {read(supp/'jobs'/meta['jobs'][0]['key']/'record.json')['start']} 至 {read(supp/'jobs'/meta['jobs'][-1]['key']/'record.json')['end']}。每项运行前后核对二进制，参数取主表同臂，仅 S1 改线程。名义限时 900 s，外部看门狗 990 s。相对、绝对及整数容差分别为 1e−4、1e−6、1e−9。按日志核对 Windows P 核掩码 0x01、0x05、0x55。","",
            f"独立 HiGHS 无松弛验流为 {stats(new)}。另有 {sum(r['original_checked'] for r in s3)} 次原尺度复验。新增异常 {sum(bool(r['issue']) for r in new)} 条。补充比较中的下界冲突 {len(conflicts)} 条。以同输入最低已验成本为参照，判据为 LB > UB + 1e−5 + 1e−9 × |UB|。原队列已披露的异常保留。验流支持可行性，不能独立证明下界。","",
            "## S1　同构 P 核强扩展","",
            f"新增 {stats(n1)}。4T 六条记录逐项对照原始 SHA、参数及输入，来源和记录哈希见 s1_core_scaling.csv。分母采用 total_time_s，含根阶段，不含外部验流。三档均达标的 {len(complete)} 例中，逐例 T₁/T₂ 与 T₁/T₄ 的中位数分别为 **{fmt(med2)}×、{fmt(med4)}×**。没有平移、截尾或插补。","",
            table("算例|1T 秒|2T 秒|4T 秒|状态 1/2/4|S₂|S₄",
                  [[a["instance"],*[fmt(x["time_s"],6) for x in (a,b,c)],"/".join(str(x["status"]) for x in (a,b,c)),fmt(a["S2"],4),fmt(a["S4"],4)] for a,b,c in paired]),"",
            "### france_S256 在相同名义预算下的搜索进展","",
            table("线程|状态|秒|节点|节点/秒|相对 1T|下界|上界|Gap (%)",
                  [[r["threads"],r["status"],fmt(r["time_s"],6),r["nodes"],fmt(r["nodes_per_s"]),fmt(r["throughput_ratio"]),fmt(r["lb"],4),fmt(r["ub"],0),fmt(r["gap_pct"],5)] for r in s1 if r["instance"]=="france_S256"]),"",
            "吞吐率为 B&B 节点数除以实际总墙钟秒数。CSV 另列仅除以 bc_time_s 的口径。截止时取最后报告的界，未将实际耗时强制改为 900 秒。搜索树会随线程数改变，吞吐倍率与达到相同最优性标准的加速比应分开解释。每档只运行一次，4T 来自此前同版本批次。","",
            "## S2　参数鲁棒性","",
            f"ρ 是潜在正态相关系数。12 个输入逐一核对 SHA-256，四组参数每组覆盖三个网络，S=256，均为 4T。{stats(s2)}。三臂共同达标 {common}/12，其中取整后成本完全一致 {equal}/{common}。","",
            table("方法|达标|101|102|107|时间 SGM (秒)|验流场景",
                  [[a,sum(r["ok"] for r in g),*[sum(r["status"]==s for r in g) for s in (101,102,107)],fmt(gm(r["score_s"]+1 for r in g if not r["issue"])-1),sum(r["checked"] for r in g)] for a in arms for g in [[r for r in s2 if r["arm"]==a]]]),"",
            table("方法|对照|有效对|胜|平|负|配对倍率|共同达标|同成本|共同达标倍率",
                  [[r["method"],r["baseline"],r["N"],r["W"],r["T"],r["L"],fmt(r["speed"],4),r["common"],r["equal_cost"],fmt(r["speed_common"],4)] for r in pairrows]),"",
            "胜平负先看是否达标（101/102 且验流通过、无异常）。双方达标时，差距低于 max(0.1 秒, 5% × 较慢耗时) 记平。双方均未达标时先看有无上界，再比较 Gap，差距小于 0.5 个百分点记平。异常配对剔除。达标计 min(T,900)，其余计 900。倍率为逐例 (1+对照秒数)/(1+方法秒数) 的几何均值，大于 1 有利于前者。截尾倍率不能外推为实际求至最优的耗时比。","",
            table("网络|α|ρ|方法|状态|秒|节点|FlowMIS|下界|上界|Gap (%)|验流|最大残差",
                  [[r["instance"].split("_S")[0],fmt(r["alpha"],2),fmt(r["rho"],2),r["arm"],r["status"],fmt(r["time_s"],4),r["nodes"],r["calls"],fmt(r["lb"],4),fmt(r["ub"],0),fmt(r["gap_pct"],5),r["checked"],f"{r['max_residual']:.2e}" if r["checked"] else "—"] for r in s2]),"",
            "## S3a　Abilene 尺度诊断","",
            "将原 S128 文件的容量、场景需求和商品基准需求以十进制精确除以 1000，固定成本、拓扑、场景概率、α 和种子保持不变。连续流按相同比例映射，二元设计的数学可行集不变。每个设计在缩放与原始输入上分别独立验流。","",
            table("方法|状态|秒|下界|上界|Gap (%)|缩放验流|残差|原尺度验流|残差",
                  [[r["arm"],r["status"],fmt(r["time_s"]),fmt(r["lb"],6),fmt(r["ub"],0),fmt(r["gap_pct"],5),r["checked"],f"{r['max_residual'] or 0:.3e}",r["original_checked"],f"{r['original_max_residual'] or 0:.3e}"] for r in s3]),"",
            ("缩放后 Auto-Benders 恢复到原尺度可行成本 15047。" if recovered else "缩放后 Auto-Benders 未恢复经过原尺度验流的成本 15047。")+
            "主表原尺度 Auto 报告 15505，已验可行设计成本 15047 更低。本诊断只比较同一算例两种尺度，不能单独确定冲突的根因，亦不替换原记录。","",
            "## S3b　france_S512 的 Mix 未决项","",
            f"归档原始记录 france_S512__mix 的总耗时 {fr['time_s']:.7f} s，超出名义预算 {fr['time_s']-900:.7f} s，其中 B&B {fr['bc_time_s']:.7f} s。CPLEX 状态 {fr['status']}，程序退出码 {f['exit']}，标记 {f['solver']['status']}。日志为 {f['issue']}。报告下界 {fr['lb']:.10f}，已验上界 {fr['ub']:.0f}，Gap {fr['gap_pct']:.8f}%，节点 {fr['nodes']}，FlowMIS 调用 {fr['calls']}。{fr['checked']} 个场景通过，最大残差 {fr['max_residual']:.3e}。","",
            "master_solver.cpp 第 542–553 行将剩余时间传给子 LP。flowmis_oracle.cpp 第 118–138 行限制在 0.01 至 5 秒，非最优 LP 返回未决并将 τ 初始化为零。近零灰区或原始残差异常也可能显示六位小数的零。主问题在限时边界退出与子 LP 时间不足相容。日志未记录该 LP 状态、精确 τ、残差或单独结束时间，无法认定子 LP 超时。保留原异常排除规则，记录结束时间包含独立验流。",""]
    if sha(supp/"manifest.json")=="30b12e7ab4e2ce09dd88630ee46bbf74ee2ce9e0c815054fc9a314da187decf6":
        report.insert(report.index("### france_S256 在相同名义预算下的搜索进展"),"五例中四例 2T 快于 1T，atlanta 反而慢约 4.1%。4T 在五例中均快于 1T，atlanta 和 r06.9 的单次倍率超过 4。搜索路径不同，一次测试不能据此推断稳定的超线性扩展。France 的 4T 吞吐为 1T 的 2.569 倍，Gap 下降 2.73 个百分点，2T 的上界略差于 1T。\n")
        report.insert(report.index("## S3a　Abilene 尺度诊断"),"PMQM 与 Mix 在 12 点均达标且成本逐点相同。PMQM 唯一负例为 polska 的 α=0.05、ρ=0.50。批量割四次超时集中在 polska 三点和 r07.7 一点，四个可行解的成本均较高。三臂共同达标的八点均同成本。不能把四次限时差异当作最优成本冲突。\n\n固定 ρ=0.50 将 α 从 0.05 提高到 0.20，三个网络的最优成本都下降，符合放宽违约预算的方向。固定 α=0.10 将 ρ 从 0 提至 0.80，成本在三个网络均升高。这是指定种子和网格的观察。四点是两组单因素对照，不能据此估计交互作用或推广到所有网络。\n")
    if any(r["issue"] for r in rows):
        report.extend(["### 需单列的补充异常",""]+[r["source"]+" "+r["issue"] for r in rows if r["issue"]])
    (out/"SUPPLEMENT_ANALYSIS.md").write_text("\n".join(report)+"\n",encoding="utf-8")
    summary=dict(binary=binary,verified=sum(r["checked"]>0 for r in new),checked=sum(r["checked"] for r in new),
                 original_checked=sum(r["original_checked"] for r in s3),conflicts=conflicts,median2=med2,median4=med4,
                 issues=[r["source"] for r in new if r["issue"]],common=common,equal=equal,pairs=pairrows,auto_recovered=recovered)
    (out/"supplement_summary.json").write_text(json.dumps(summary,indent=2),encoding="utf-8")
    print(json.dumps(summary,indent=2))

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("supp","core","data","out"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    build(a.supp,a.core,a.data,a.out)
