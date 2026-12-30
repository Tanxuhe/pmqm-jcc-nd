"""Run one paper arm and save its raw design and independent validation."""
import argparse
from pathlib import Path
import subprocess
import revision as rev

arms="pmqm mix batch first plain enhanced auto strict single two raw_prefix metric metric_trunc root00 root10 root01 root11".split()
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument("arm",choices=arms)
ap.add_argument("input",type=Path)
ap.add_argument("out",type=Path)
ap.add_argument("--threads",type=int,choices=[1,2,4],default=4)
ap.add_argument("--limit",type=int,default=900)
ap.add_argument("--show",action="store_true",help="Print equivalent solver options only")
a=ap.parse_args()
args=rev.options(a.arm,a.limit)
args[args.index("--threads")+1]=str(a.threads)
p=a.input.resolve()
if a.show:
    print(subprocess.list2cmdline([str(rev.EXE),"--input",str(p),*args]))
else:
    out=a.out.resolve()
    out.mkdir(exist_ok=False,parents=True)
    job=dict(key=p.stem+"__"+a.arm,phase="single",arm=a.arm,path=str(p),instance=p.stem,
             input_hash=rev.sha(p),args=args,limit=a.limit)
    r=rev.run_one(job,out,rev.sha(rev.EXE))
    print(r.get("solver",{}),r.get("verified",{}))
    if r.get("issue"):
        raise SystemExit(r["issue"])
