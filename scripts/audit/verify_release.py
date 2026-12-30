"""Check the two release trees and optionally repeat independent per-scenario verification."""
import argparse, hashlib, json, sys
from pathlib import Path

def read(p):
    return json.loads(p.read_text(encoding="utf-8-sig"))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(flag,item):
    if not flag:
        raise ValueError(item)

repo=Path(__file__).resolve().parents[2]
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("results",type=Path)
ap.add_argument("--solver",type=Path,help="optional original frozen executable")
ap.add_argument("--recheck",choices=("main","supplement","all"))
a=ap.parse_args()
pack=a.results.resolve()
m=read(pack/"MANIFEST_SHA256.json")
expected="29ed948e40ed5b31c062074a901992a0fbcda978e855e2b85ede73b2f6d90baf"
check(m["solver_sha256"]==expected,"solver version")
if a.solver:
    check(digest(a.solver)==expected,"solver")
    check(digest(a.solver.with_name("cplex2220.dll"))==m["cplex_sha256"],"runtime")
for base,key in ((repo,"code_files"),(pack,"package_files")):
    for path,h in m[key].items():
        f=(base/path).resolve()
        check(base in f.parents and digest(f)==h,path)
    if base==pack:
        actual={p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file()}
        check(actual==set(m[key])|{"MANIFEST_SHA256.json"},"unexpected package files")
    print("Verified",len(m[key]),key)
data=pack/"instances"
inputs={e["sha256"]:data/e["path"] for e in read(data/"manifest.json")["inputs"]}
scaled=pack/"supplement_runs/diag/abilene_S128_scaled.jcc"
inputs[digest(scaled)]=scaled
if a.recheck:
    sys.path.insert(0,str(repo/"scripts/experiments"))
    from check_design import verify
for scope,name,count in (("main","core_844_runs",844),("supplement","supplement_runs",50)):
    d=pack/name
    meta=read(d/"manifest.json")
    check(meta["solver_sha256"]==expected and meta["cplex_sha256"]==m["cplex_sha256"],name)
    check(len(meta["jobs"])==len(list((d/"jobs").glob("*/record.json")))==count,name)
    checked=0
    for j in meta["jobs"]:
        f=d/"jobs"/j["key"]
        r=read(f/"record.json")
        check(all(r[k]==v for k,v in j.items()) and r["binary"]==expected and j["input_hash"] in inputs,j["key"])
        if scope=="supplement":
            check(r["post_sha256"]==expected,j["key"])
        if a.recheck not in (scope,"all") or not r.get("verified"):
            continue
        design=f/("attempt"+str(r["attempt"]))/"design.json"
        tasks=[(inputs[j["input_hash"]],r["verified"])]
        if j["phase"]=="S3a":
            tasks.append((inputs[j["original_sha256"]],r["original_verified"]))
        for source,ref in tasks:
            v=verify(source,design,r["solver"])
            check(v["cost"]==ref["cost"] and v["checked"]==ref["checked"],j["key"])
            checked+=v["checked"]
    print(scope,count,"records verified,",checked,"scenario LPs repeated")
