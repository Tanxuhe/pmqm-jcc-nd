"""Summarize validated runs; flag bounds above independently verified costs."""
import csv
import math
import os
import time
from collections import Counter
from statistics import mean, median, geometric_mean as gm


def publish(tmp, target):
    # Windows readers (including spreadsheets) can temporarily hold a deny-delete
    # handle. Preserve the run even when a human is looking at a previous export.
    for delay in (0, .05, .1, .25, .5, 1, 2):
        time.sleep(delay)
        try:
            os.replace(tmp, target)
            return
        except PermissionError:
            pass
    if target.name in ("summary.md", "runs.csv", "status.json"):
        alt=target.with_name(target.stem+".latest"+target.suffix)
        os.replace(tmp,alt)
        print("Locked export, wrote",alt,flush=True)
    else:
        raise PermissionError(str(target))


def summarize(out, rows, main):
    records = []
    upper = {}
    for r in rows:
        v = r.get("verified")
        i = r["instance"]
        if v:
            upper[i] = min(upper.get(i, math.inf), v["cost"])
    for r in rows:
        d = r.get("solver", {})
        i = r["instance"]
        issue = r.get("issue", "")
        if i in upper and d.get("best_bound",0)>upper[i]+1e-5+1e-9*upper[i]:
            issue = (issue+" bound exceeds verified cost").strip()
        optimal = d.get("status_code") in (101,102) and "verified" in r and not issue
        if optimal and r["verified"]["cost"]>upper[i]+max(1e-5,abs(upper[i])*1e-9):
            if d["status_code"]==101:
                issue = "reported optimum above verified cost"
                optimal = False
        records.append(dict(instance=i, arm=r["arm"], phase=r["phase"], issue=issue,
                            accepted=optimal, **{k:d.get(k) for k in (
                            "status","status_code","total_time_s","best_bound","root_lp_base","bc_nodes",
                            "rays","metric_stronger","fallback_cuts","unresolved","reduce","flowmis_lp_calls")},
                            gap=d.get("gap_pct") if "verified" in r else None,
                            **r.get("verified",{})))
    if not records:
        return
    tmp=out/"runs.csv.tmp"
    with tmp.open("w",encoding="utf-8-sig",newline="") as fp:
        writer=csv.DictWriter(fp,fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)
    publish(tmp,out/"runs.csv")
    bad=[r for r in records if r["issue"]]
    lines=["# 修订版实验摘要", "", f"已归档 {len(rows)} 项，其中 {len(bad)} 项异常或存在界冲突。验证通过的活跃场景合计 {sum(r.get('checked',0) for r in records)} 次，含重复设计。",
           "","仅统计已完成的记录。下表限主算例及 900 秒协议。异常行不进入耗时与 Gap。101、102 分别表示求解器普通最优和容差最优，均要求独立验流通过。", "",
           "|方法|已运行|异常|101|102|SGM 秒|平均 Gap %|Gap 分母|兜底割|",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    by={}
    def tm(r):
        return min(900,r["total_time_s"]) if r["accepted"] else 900
    for arm in ("pmqm","mix","batch","first","plain","enhanced","auto","strict","two","single",
                "raw_prefix","metric","metric_trunc"):
        group=[r for r in records if r["instance"] in main and r["arm"]==arm]
        if not group:
            continue
        data=[r for r in group if not r["issue"]]
        by[arm]={r["instance"]:r for r in data}
        codes=Counter(r["status_code"] for r in data if r["accepted"])
        gaps=[r["gap"] for r in data if r["gap"] is not None]
        sg=f"{gm(tm(r)+1 for r in data)-1:.3f}" if data else "—"
        gap=f"{mean(gaps):.4f}" if gaps else "—"
        lines.append(f"|{arm}|{len(group)}|{len(group)-len(data)}|{codes[101]}|{codes[102]}|{sg}|{gap}|{len(gaps)}|{sum(r['fallback_cuts'] or 0 for r in data)}|")
    lines.extend(["","未达标的正常运行按 900 秒计，时间平移 1 秒。验流验证的是设计可行性，不能单独证明最优。",""])
    for arm in ("mix","batch","first","plain","enhanced","auto","two","single"):
        pairs=[(r,by[arm][i]) for i,r in by.get("pmqm",{}).items() if i in by.get(arm,{})]
        if pairs:
            speed=gm((1+tm(b))/(1+tm(a)) for a,b in pairs)
            hard=[(a,b) for a,b in pairs if not a["accepted"] and not b["accepted"]]
            lines.append(f"- PMQM 对 {arm}，共 {len(pairs)} 对，配对平移加速 {speed:.3f} 倍。双方未达标的 {len(hard)} 对中，PMQM 下界更高 {sum(a['best_bound']>b['best_bound']+1e-6 for a,b in hard)} 对。")
    roots={(r["instance"],r["arm"]):r["root_lp_base"] for r in records if not r["issue"] and r["arm"].startswith("root")}
    names=[i for i in main if all((i,"root"+j) in roots for j in ("00","10","01","11"))]
    if names:
        lines.extend(["",f"## 初始 LP 四格比较（{len(names)} 个完整配对）",""])
        for j,label in [("10","仅条件均值"),("01","仅节点割"),("11","两者同时开启")]:
            change=[100*(roots[i,"root"+j]/roots[i,"root00"]-1) for i in names if roots[i,"root00"]>0]
            if change:
                lines.append(f"- {label}相对原始均值的根界涨幅，均值 {mean(change):.2f}%，中位数 {median(change):.2f}%。")
    lines.extend(["","## 零 Gap 专项",""])
    for r in records:
        if r["arm"]=="strict" and r["instance"] in main:
            lines.append(f"- {r['instance']}，状态 {r['status']}，验流成本 {r.get('cost','—')}，下界 {r['best_bound']}，异常 {r['issue'] or '无'}。")
    lines.extend(["","## 需核查记录",""])
    lines += [f"- {r['instance']} / {r['arm']}，{r['issue'].strip().splitlines()[-1]}" for r in bad]
    tmp=out/"summary.md.tmp"
    tmp.write_text("\n".join(lines)+"\n",encoding="utf-8")
    publish(tmp,out/"summary.md")
