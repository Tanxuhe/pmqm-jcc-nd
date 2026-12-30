"""Run S1-S3 using the same solver, options and verifier as a 844-job campaign."""
import argparse
from pathlib import Path
from decimal import Decimal
import os, sys, re, traceback, platform
import numpy, scipy
import revision as rev
from revision import sha, read, save, now, options, run_one, verify

FROZEN = "29ed948e40ed5b31c062074a901992a0fbcda978e855e2b85ede73b2f6d90baf"
S1 = "atlanta_S512 france_S256 nobel_us_S512 polska_S512 r06_9_S512 r07_7_S512".split()
GRID = [(5,50),(20,50),(10,0),(10,80)]
ARMS = ("pmqm","mix","batch")
MASK = {1:1,2:5,4:85}
def require(ok, message):
    if not ok:
        raise RuntimeError(str(message))

def scaled(path, target):
    lines = path.read_text().splitlines()
    a,k,s = map(int,lines[0].split()[3:6])
    require(len(lines)==4+a+k+s, "unexpected dimensions")
    for i in range(2,len(lines)):
        if i in (2+a,3+a+k):
            continue
        values=lines[i].split()
        start=3 if i<2+a else 2 if i<3+a+k else 1
        for j in range(start,len(values)):
            x=Decimal(values[j])
            values[j]=format(x/1000,"f")
            require(Decimal(values[j])*1000==x,"scaling error")
        lines[i]=" ".join(values)
    data=("\n".join(lines)+"\n").encode("ascii")
    if target.exists():
        require(target.read_bytes()==data,"diagnostic input changed")
    else:
        target.write_bytes(data)

def run(out,core,data,expected):
    binary=sha(rev.EXE)
    old=read(core/"manifest.json")
    dll=sha(rev.EXE.with_name("cplex2220.dll"))
    require(binary==old["solver_sha256"]==expected and dll==old["cplex_sha256"],"solver/runtime mismatch")
    require(read(core/"status.json")["completed"]==len(old["jobs"])==844,"missing main jobs")
    refs={j["key"]:j for j in old["jobs"]}
    sources={}
    for x in (Path(__file__),Path(rev.__file__),Path(rev.__file__).with_name("check_design.py"),
              Path(rev.__file__).with_name("revision_summary.py")):
        sources[x.name]=sha(x)
    for n in ("revision.py","check_design.py","revision_summary.py"):
        require(sources[n]==next(h for f,h in old["source"].items() if Path(f).name==n),n)
    diag=out/"diag"
    diag.mkdir(exist_ok=True)
    jobs=[]
    reuse=[]
    def locate(instance):
        ref=refs[instance+"__pmqm"]
        p=data/Path(ref["path"]).parent.name/(instance+".jcc")
        require(sha(p)==ref["input_hash"],instance)
        return p
    def add(phase,p,arm,t=4,**extra):
        args=options(arm,900)
        require(args==refs["abilene_S128__"+arm]["args"],arm)
        args[args.index("--threads")+1]=str(t)
        jobs.append(dict(key=f"{phase}_{p.stem}__{arm}_{t}T",phase=phase,instance=p.stem,arm=arm,
                         threads=t,mask=hex(MASK[t]),args=args,path=str(p),input_hash=sha(p),limit=900,**extra))
    for ix,i in enumerate(S1):
        p=locate(i)
        ref=refs[i+"__pmqm"]
        f=core/"jobs"/ref["key"]/"record.json"
        r=read(f)
        require(r["binary"]==binary and r["args"]==options("pmqm",900) and r["input_hash"]==sha(p)
                and not r.get("issue") and r["verified"]["max_residual"]<=1e-7 and
                b"0x55 (threads=4" in (f.parent/("attempt"+str(r["attempt"]))/"console.log").read_bytes(),i)
        reuse.append(dict(instance=i,source=f.relative_to(core).as_posix(),sha256=sha(f)))
        for t in ((1,2) if ix%2==0 else (2,1)):
            add("S1",p,"pmqm",t)
    b=data/"batch3b_scaling_sensitivity"
    manifest=read(b/"manifest.json")
    grid={e["instance"]:e for e in manifest["sensitivity"]}
    package=read(data.parent/"MANIFEST_SHA256.json")["package_files"]
    for net in ("r07_7","polska","abilene"):
        for alpha,rho in GRID:
            name=f"{net}_S256_alpha{alpha:03}_rho{rho:03}.jcc"
            entry=grid[name]
            p=b/entry["path"]
            info=p.open().readline().split()
            require(sha(p)==entry["sha256"]==package[p.relative_to(data.parent).as_posix()]["sha256"]
                    and float(info[6])==entry["alpha"]==alpha/100 and entry["rho"]==rho/100 and info[5]=="256",name)
            rotation=(len(jobs)//3)%3
            for arm in ARMS[rotation:]+ARMS[:rotation]:
                add("S2",p,arm,alpha=alpha/100,rho=rho/100)
    original=locate("abilene_S128")
    p=diag/"abilene_S128_scaled.jcc"
    scaled(original,p)
    for arm in ("auto","pmqm"):
        add("S3a",p,arm,original=str(original),original_sha256=sha(original))
    require(len(jobs)==len({x["key"] for x in jobs})==50,"job count")
    meta=dict(solver_sha256=binary,cplex_sha256=dll,source=sources,python=platform.python_version(),
              numpy=numpy.__version__,scipy=scipy.__version__,core_manifest_sha256=sha(core/"manifest.json"),
              reused_4T=reuse,jobs=jobs)
    mp=out/"manifest.json"
    if mp.exists():
        require(read(mp)==meta,"resume mismatch")
    else:
        save(mp,meta)
    rows=[]
    def state(value,current=None):
        save(out/"status.json",dict(state=value,current=current,completed=len(rows),planned=len(jobs),
             updated=now(),pid=os.getpid(),issues=[r["key"] for r in rows if r.get("issue")],binary=sha(rev.EXE)))
    for job in jobs:
        if (out/"PAUSE").exists():
            state("paused")
            return
        key=job["key"]
        f=out/"jobs"/key/"record.json"
        require(sha(rev.EXE)==binary and sha(Path(job["path"]))==job["input_hash"],key)
        if f.exists():
            r=read(f)
            require(r["binary"]==binary and all(r[k]==v for k,v in job.items()),key)
        else:
            state("running",key)
            print(now(),len(rows)+1,key,flush=True)
            r=run_one(job,out,binary)
        d=f.parent/("attempt"+str(r["attempt"]))
        if r.get("post_sha256"):
            require(r["post_sha256"]==binary and r["files"]=={x.name:sha(x) for x in d.iterdir() if x.is_file()},key)
        else:
            r["post_sha256"]=sha(rev.EXE)
            require(r["post_sha256"]==binary and sha(rev.EXE.with_name("cplex2220.dll"))==dll,key)
            r["files"]={x.name:sha(x) for x in d.iterdir() if x.is_file()}
            match=re.search(rb"mask 0x([a-fA-F0-9]+) \(threads=(\d+)",(d/"console.log").read_bytes())
            if not match or int(match[1],16)!=MASK[job["threads"]] or int(match[2])!=job["threads"]:
                r.setdefault("issue","affinity unconfirmed")
            if job["phase"]=="S3a" and (d/"design.json").exists():
                require(sha(original)==job["original_sha256"],"original changed")
                try:
                    r["original_verified"]=verify(original,d/"design.json",r["solver"])
                except Exception:
                    r["original_error"]=traceback.format_exc()
                    r.setdefault("issue","original verification failed")
            save(f,r)
        rows.append(r)
        print(now(),key,r.get("verified"),r.get("issue",""),flush=True)
        if len(rows)>=3 and all(x.get("issue") for x in rows[-3:]):
            raise RuntimeError("three consecutive issues")
    state("finished")

if __name__=="__main__":
    import msvcrt
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--core",required=True,type=Path)
    ap.add_argument("--data",required=True,type=Path)
    ap.add_argument("--expected",default=FROZEN,help="override only for a separate rebuilt campaign")
    a=ap.parse_args()
    out=a.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            run(out,a.core.resolve(),a.data.resolve(),a.expected)
        except Exception:
            save(out/"failed.json",dict(time=now(),error=traceback.format_exc()))
            raise
