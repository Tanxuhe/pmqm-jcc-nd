"""Official Canad .dow parsing and reproducible correlated lognormal scenarios."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Arc:
    tail: int
    head: int
    cost: float
    capacity: float
    fixed_cost: float


@dataclass(frozen=True)
class Commodity:
    origin: int
    destination: int
    demand: float


@dataclass(frozen=True)
class Instance:
    name: str
    n_nodes: int
    arcs: tuple[Arc, ...]
    commodities: tuple[Commodity, ...]


def parse_dow(path: Path) -> Instance:
    path = Path(path)
    lines = [line.split() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 2 or not lines[0][0].upper().startswith("MULTIGEN"):
        raise ValueError(f"{path}: missing MULTIGEN header")
    n, a_count, k_count = map(int, lines[1][:3])
    arc_rows = lines[2:2+a_count]
    com_rows = lines[2+a_count:2+a_count+k_count]
    assert len(arc_rows) == a_count and len(com_rows) == k_count
    assert len(lines) == 2+a_count+k_count, f"{path}: trailing records"
    arcs=[]
    for row in arc_rows:
        if len(row) < 5: raise ValueError(f"{path}: malformed arc {row}")
        tail, head = int(row[0])-1, int(row[1])-1
        cost, cap, fixed = map(float,row[2:5])
        assert 0 <= tail < n and 0 <= head < n and tail != head
        assert cost >= 0 and cap > 0 and fixed >= 0
        arcs.append(Arc(tail,head,cost,cap,fixed))
    commodities=[]
    for row in com_rows:
        if len(row) != 3: raise ValueError(f"{path}: malformed commodity {row}")
        origin,destination=int(row[0])-1,int(row[1])-1
        demand=float(row[2])
        assert 0 <= origin < n and 0 <= destination < n and origin != destination and demand > 0
        commodities.append(Commodity(origin,destination,demand))
    inst=Instance(path.name,n,tuple(arcs),tuple(commodities))
    adj=[[] for _ in range(n)]
    for arc in arcs: adj[arc.tail].append(arc.head)
    for k,c in enumerate(commodities):
        seen={c.origin}; stack=[c.origin]
        while stack:
            i=stack.pop()
            for j in adj[i]:
                if j not in seen: seen.add(j);stack.append(j)
        assert c.destination in seen, f"{path}: commodity {k} has no full-network directed path"
    return inst


def scenarios(inst: Instance, count: int, seed: int = 42, rho: float = .5, cv: float = .25) -> dict:
    rng=np.random.default_rng(seed)
    k=len(inst.commodities)
    d0=np.asarray([c.demand for c in inst.commodities],dtype=float)
    sigma=float(np.sqrt(np.log(1.0+cv*cv)))
    mu=-.5*sigma*sigma
    z_global=rng.standard_normal(count)
    z_ind=rng.standard_normal((count,k))
    z_corr=np.sqrt(rho)*z_global[:,None]+np.sqrt(1.0-rho)*z_ind
    demand=d0[None,:]*np.exp(mu+sigma*z_corr)
    return {"instance":inst.name,"n_scenarios":count,"seed":seed,"rho":rho,"cv":cv,
            "demand":demand.tolist()}


def load_or_generate(inst: Instance, count: int, data_dir: Path) -> dict:
    folder=Path(data_dir)/"scenarios";folder.mkdir(parents=True,exist_ok=True)
    path=folder/f"{Path(inst.name).stem}_S{count}_seed42_cv025_rho05.json"
    if path.exists():
        payload=json.loads(path.read_text(encoding="utf-8"))
    else:
        payload=scenarios(inst,count)
        path.write_text(json.dumps(payload,indent=2),encoding="utf-8")
    assert payload["instance"]==inst.name and payload["n_scenarios"]==count
    return payload
