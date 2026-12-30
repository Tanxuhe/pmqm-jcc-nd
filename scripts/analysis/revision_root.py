"""Compute within-instance paired root effects from a complete factorial block."""
import csv
import json
from pathlib import Path, PureWindowsPath
from statistics import mean, median
import sys

out = Path(sys.argv[1]).resolve()
dest = Path(sys.argv[2]).resolve()
dest.mkdir(exist_ok=True,parents=True)
manifest = json.loads((out/"manifest.json").read_text(encoding="utf-8"))
rows = {}
for j in manifest["jobs"]:
    if j["phase"] != "root":
        continue
    f = out/"jobs"/j["key"]/"record.json"
    r = json.loads(f.read_text(encoding="utf-8"))
    d = r["solver"]
    if ("issue" in r or d["status"] != "root_lp_only" or d["root_lp_base"] <= 0
        or r["binary"] != manifest["solver_sha256"] or r["input_hash"] != j["input_hash"]
        or r["args"] != j["args"]):
        raise ValueError(j["key"])
    family = {"batch1_canadr_54":"Canad-R", "batch2_sndlib_19":"SNDlib",
              "batch3a_dense_8":"Dense"}[PureWindowsPath(j["path"]).parent.name]
    row = rows.setdefault(j["instance"], dict(instance=j["instance"], family=family))
    row[j["arm"]] = d["root_lp_base"]
if sorted(rows) != manifest["main"] or len(rows) != 80:
    raise ValueError("Missing cases")
pairs = [("10","00","仅条件均值"), ("01","00","仅节点割"), ("11","00","同时加入"),
         ("11","01","已有节点割，再加条件均值"), ("11","10","已有条件均值，再加节点割")]
for r in rows.values():
    for x,y,_ in pairs:
        r[f"{x}_vs_{y}_pct"] = 100*(r["root"+x]/r["root"+y]-1)
with (dest/"root_pairs.csv").open("w", encoding="utf-8-sig", newline="") as fp:
    writer=csv.DictWriter(fp,fieldnames=list(next(iter(rows.values()))))
    writer.writeheader()
    writer.writerows(rows[k] for k in sorted(rows))
lines = ["# 80 例初始 LP 配对消融","",
         "320 次求解均来自同一二进制，所有组均关闭预热。00 是原始均值式，10 更换分母，01 仅加节点割，11 两者同时开启。统计量为每例相对基准的百分比变化，再对同组实例等权汇总。改善次数以大于 0.00001 个百分点为准。","",
         "|组别|变更|分母|均值|中位数|改善数|","|---|---|---|---:|---:|---:|"]
for family in ("全部","Canad-R","SNDlib","Dense"):
    for x,y,label in pairs:
        v=[r[f"{x}_vs_{y}_pct"] for r in rows.values() if family in ("全部",r["family"])]
        lines.append(f"|{family}|{label}|{y}|{mean(v):.2f}%|{median(v):.2f}%|{sum(t>1e-5 for t in v)}/{len(v)}|")
lines.extend(["","## 解释","",
              "节点割贡献了大部分初始下界提升。条件均值单独加入时全部实例均改善，已有节点割时仍有 58 例改善，其中包括全部 18 个 SNDlib 实例。两项作用有重叠，不能把各自相对 00 的百分比相加。",
              "","这是优化预热之前的连续松弛值，不能据此推断分支节点数或运行时间同比例减少。不同场景数共享部分基础网络，这些数值是描述性配对结果。逐例值见 [root_pairs.csv](root_pairs.csv)。"])
(dest/"ROOT_ANALYSIS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
