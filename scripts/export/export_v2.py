"""Export the 97 paper inputs to a new directory, regenerating all stochastic scenario rows."""
import argparse
import hashlib
import json
from pathlib import Path
from canad_loader import Instance, Commodity, scenarios

def export(src, dst):
    manifest=json.loads((src/"manifest.json").read_text(encoding="utf-8"))
    if len(manifest["inputs"])!=97 or dst.exists() or src in dst.parents:
        raise ValueError("Expected the official input set and a new destination outside it")
    dst.mkdir(parents=True)
    for spec in manifest["inputs"]:
        rel=Path(spec["path"])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(rel)
        raw=(src/rel).read_bytes()
        if hashlib.sha256(raw).hexdigest()!=spec["sha256"]:
            raise ValueError(rel)
        if spec["group"]!="gate":
            sep="\r\n" if b"\r\n" in raw else "\n"
            lines=raw.decode("ascii").splitlines()
            _,name,n,a,k,s,_,seed=lines[0].split()
            a,k,s=map(int,(a,k,s))
            commodities=[]
            for line in lines[3+a:3+a+k]:
                u,v,d=line.split()
                commodities.append(Commodity(int(u),int(v),float(d)))
            inst=Instance(name,int(n),(),tuple(commodities))
            rows=scenarios(inst,spec["draw_count"],int(seed),spec["rho"],manifest["cv"])["demand"][:s]
            lines=lines[:4+a+k]+[" ".join([f"{1/s:.15g}"]+[f"{x:.15g}" for x in row]) for row in rows]
            result=(sep.join(lines)+sep).encode("ascii")
            if raw!=result:
                raise ValueError(f"Scenario serialization differs for {rel}. Check the NumPy and platform versions.")
            raw=result
        target=dst/rel
        target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes(raw)
    for p in src.rglob("manifest.json"):
        (dst/p.relative_to(src)).write_bytes(p.read_bytes())
    print("97 verified inputs, including 94 regenerated demand matrices and three gate fixtures")

if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source",type=Path)
    ap.add_argument("out",type=Path)
    a=ap.parse_args()
    export(a.source.resolve(),a.out.resolve())
