"""Independent rounded-design verification using a feasibility LP, no FlowMIS."""
from pathlib import Path
import json
import math
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csr_matrix, eye, kron


def verify(path: Path, solution: Path, result: dict) -> dict:
    lines = path.read_text().splitlines()
    _, name, n, a, k, s, alpha, _ = lines[0].split()
    n, a, k, s = map(int, (n, a, k, s))
    arcs = np.loadtxt(lines[2:2+a], ndmin=2)
    pairs = np.loadtxt(lines[3+a:3+a+k], ndmin=2)
    demand = np.loadtxt(lines[4+a+k:], ndmin=2)
    obj = json.loads(solution.read_text())
    if (name != obj["instance"] or name != result["instance"] or
            obj["method"] != result["method"] or demand.shape != (s, k+1) or
            not np.allclose(demand[:, 0]*s, 1, atol=1e-10, rtol=0)):
        raise ValueError("mismatched instance or method")
    v = np.array(obj["y"] + obj["z"])
    if len(obj["y"]) != a or len(obj["z"]) != s or not np.isfinite(v).all():
        raise ValueError("bad binary vector")
    residual = float(np.max(np.abs(np.rint(v)-v)))
    if residual > 1e-6 or not np.isin(np.rint(v), [0, 1]).all():
        raise ValueError("nonintegral final decision")
    y, z = np.rint(v[:a]), np.rint(v[a:])
    cost = float(y @ arcs[:, 2])
    if z.sum() > math.floor(s*float(alpha)+1e-12) or not all(
            math.isclose(cost, value, abs_tol=1e-5, rel_tol=1e-9)
            for value in (result["incumbent"], obj["objective"])):
        raise ValueError("budget or cost mismatch")
    # Delete only closed arcs. All nodes, including sources and sinks, get equality rows.
    arcs = arcs[y == 1]
    m = len(arcs)
    incidence = np.zeros((n, m))
    signed = np.zeros((k, n))
    for j, (u, v, *_) in enumerate(arcs):
        incidence[int(u), j], incidence[int(v), j] = 1, -1
    for j, (u, v, _) in enumerate(pairs):
        signed[j, int(u)], signed[j, int(v)] = 1, -1
    eq = kron(eye(k), csr_matrix(incidence), format="csr")
    cap = kron(np.ones((1, k)), eye(m), format="csr")
    ub = arcs[:, 3]
    active = np.flatnonzero(z == 0)
    worst = 0.0
    for i in active:
        rhs = (signed*demand[i, 1:, None]).ravel()
        lp = linprog(np.zeros(k*m), A_ub=cap, b_ub=ub, A_eq=eq, b_eq=rhs,
                     method="highs-ds", options={"primal_feasibility_tolerance": 1e-8})
        if not lp.success:
            raise ValueError(f"scenario {i+1}, HiGHS {lp.status}: {lp.message}")
        err = max(float(abs(eq@lp.x-rhs).max()), float((cap@lp.x-ub).max()), float(-lp.x.min()))
        if not math.isfinite(err) or err > 1e-7:
            raise ValueError(f"scenario {i+1}, residual {err}")
        worst = max(worst, err)
    return dict(cost=cost, checked=len(active), max_residual=worst, binary_residual=residual)
