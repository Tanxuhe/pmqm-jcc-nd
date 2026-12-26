from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

import hashlib
import json
import os
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

PROJECT = Path(__file__).resolve().parents[2]
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
DATA = PROJECT / "data_jcc_batch2_sndlib"
OUT = PROJECT / "results_batch3b"
STEP0 = OUT / "step0"
EXPECTED = {"abilene_S128": 15047.0, "abilene_S256": 16543.0}
LIMIT = 900.0


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def parse_jcc(path: Path) -> dict:
    lines = path.read_text(encoding="ascii").splitlines()
    header = lines[0].split()
    if len(header) != 8 or header[0] != "JCC_V1":
        raise ValueError(f"Bad JCC header: {path}")
    n_nodes, n_arcs, n_commodities, n_scenarios = map(int, header[2:6])
    alpha = float(header[6])
    start = 2
    arcs = []
    for line in lines[start:start + n_arcs]:
        tail, head, fixed, capacity = line.split()
        arcs.append((int(tail), int(head), float(fixed), float(capacity)))
    marker = start + n_arcs
    if lines[marker] != "COMMODITIES":
        raise ValueError(f"Missing COMMODITIES section in {path}")
    commodities = []
    for line in lines[marker + 1:marker + 1 + n_commodities]:
        origin, destination, base_demand = line.split()
        commodities.append((int(origin), int(destination), float(base_demand)))
    scenario_marker = marker + 1 + n_commodities
    if lines[scenario_marker] != "SCENARIOS":
        raise ValueError(f"Missing SCENARIOS section in {path}")
    demand = np.asarray([[float(value) for value in line.split()[1:]]
                         for line in lines[scenario_marker + 1:]], dtype=float)
    if demand.shape != (n_scenarios, n_commodities):
        raise ValueError(f"Demand dimensions invalid in {path}: {demand.shape}")
    return {"n_nodes": n_nodes, "n_arcs": n_arcs, "n_commodities": n_commodities,
            "n_scenarios": n_scenarios, "alpha": alpha, "arcs": arcs,
            "commodities": commodities, "demand": demand}


def verify_solution(path: Path, solution_path: Path, result_path: Path) -> dict:
    model = parse_jcc(path)
    dumped = json.loads(solution_path.read_text(encoding="utf-8"))
    result = json.loads(result_path.read_text(encoding="utf-8"))
    y = np.asarray(dumped["y"], dtype=float)
    z = np.asarray(dumped["z"], dtype=float)
    demand = model["demand"]
    if y.shape != (model["n_arcs"],) or z.shape != (model["n_scenarios"],):
        raise RuntimeError(f"{path.name}: y/z length mismatch")
    k_alpha = int(np.floor(model["alpha"] * model["n_scenarios"]))
    fixed = np.asarray([arc[2] for arc in model["arcs"]], dtype=float)
    capacity = np.asarray([arc[3] for arc in model["arcs"]], dtype=float)
    open_cost = float(np.dot(fixed, y))
    objective_error = abs(open_cost - EXPECTED[path.stem])
    binary_residual = float(max(np.max(np.abs(y - np.rint(y))), np.max(np.abs(z - np.rint(z)))))
    z_count = int(np.rint(z).sum())
    active = [scenario for scenario in range(model["n_scenarios"]) if z[scenario] < 0.5]
    A, K, N = model["n_arcs"], model["n_commodities"], model["n_nodes"]
    x_count = A * K
    served_offset = x_count
    tau_index = x_count + K

    eq_rows, eq_cols, eq_values = [], [], []
    for k, (origin, destination, _) in enumerate(model["commodities"]):
        row0 = k * N
        for a, (tail, head, _, _) in enumerate(model["arcs"]):
            col = a * K + k
            eq_rows.extend((row0 + tail, row0 + head))
            eq_cols.extend((col, col))
            eq_values.extend((1.0, -1.0))
        eq_rows.extend((row0 + origin, row0 + destination))
        eq_cols.extend((served_offset + k, served_offset + k))
        eq_values.extend((-1.0, 1.0))
    a_eq = coo_matrix((eq_values, (eq_rows, eq_cols)), shape=(N * K, tau_index + 1)).tocsr()

    ub_rows, ub_cols, ub_values = [], [], []
    for a in range(A):
        for k in range(K):
            ub_rows.append(a); ub_cols.append(a * K + k); ub_values.append(1.0)
    for k in range(K):
        row = A + k
        ub_rows.extend((row, row))
        ub_cols.extend((served_offset + k, tau_index))
        ub_values.extend((-1.0, -1.0))
    a_ub = coo_matrix((ub_values, (ub_rows, ub_cols)), shape=(A + K, tau_index + 1)).tocsr()
    bounds = [(0.0, None)] * x_count

    active_checks = []
    max_residual = 0.0
    max_tau = 0.0
    max_tau_relative_to_min_demand = 0.0
    failures = []
    for index, scenario in enumerate(active, 1):
        b_ub = np.asarray([capacity[a] * y[a] for a in range(A)] +
                          [-float(demand[scenario, k]) for k in range(K)], dtype=float)
        b_eq = np.zeros(N * K, dtype=float)
        scenario_bounds = bounds + [(0.0, float(demand[scenario, k])) for k in range(K)] + [(0.0, None)]
        objective = np.zeros(tau_index + 1, dtype=float)
        objective[tau_index] = 1.0
        lp = linprog(objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                     bounds=scenario_bounds, method="highs-ds", options={"presolve": True})
        if not lp.success or lp.x is None:
            record = {"scenario_1based": scenario + 1, "status": int(lp.status),
                      "message": lp.message, "tau_highs": None,
                      "min_demand": float(np.min(demand[scenario]))}
            failures.append(record)
            active_checks.append(record)
            continue
        flow = lp.x[:x_count].reshape((A, K))
        served = lp.x[served_offset:tau_index]
        tau = float(lp.x[tau_index])
        balance = np.zeros((K, N), dtype=float)
        for a, (tail, head, _, _) in enumerate(model["arcs"]):
            balance[:, tail] += flow[a, :]
            balance[:, head] -= flow[a, :]
        for k, (origin, destination, _) in enumerate(model["commodities"]):
            balance[k, origin] -= served[k]
            balance[k, destination] += served[k]
        capacity_use = flow.sum(axis=1)
        capacity_violation = np.maximum(capacity_use - capacity * y, 0.0)
        service_violation = np.maximum(demand[scenario] - served - tau, 0.0)
        lower_bound_violation = max(0.0, -float(np.min(flow)), -float(np.min(served)), -tau)
        upper_bound_violation = float(np.max(np.maximum(served - demand[scenario], 0.0)))
        residual = max(float(np.max(np.abs(balance))), float(np.max(capacity_violation)),
                       float(np.max(service_violation)), lower_bound_violation, upper_bound_violation)
        min_demand = float(np.min(demand[scenario]))
        relative_tau = tau / min_demand if min_demand > 0.0 else float("inf")
        max_residual = max(max_residual, residual)
        max_tau = max(max_tau, tau)
        max_tau_relative_to_min_demand = max(max_tau_relative_to_min_demand, relative_tau)
        record = {"scenario_1based": scenario + 1, "tau_highs": tau,
                  "relative_tau_to_min_demand": relative_tau, "min_demand": min_demand,
                  "max_flow_conservation_residual": float(np.max(np.abs(balance))),
                  "max_capacity_violation": float(np.max(capacity_violation)),
                  "max_primal_residual": residual}
        active_checks.append(record)
        if (index % 32 == 0) or index == len(active):
            print(f"[HIGHS] {path.name} active {index}/{len(active)} "
                  f"max_tau={max_tau:.3g} max_residual={max_residual:.3g}", flush=True)

    all_lp_solved = len(failures) == 0 and len(active_checks) == len(active)
    cplex_proven = "integer optimal" in str(result.get("status", "")).lower()
    passed = (cplex_proven and objective_error <= 1e-6 and z_count <= k_alpha and binary_residual <= 1e-8 and
              all_lp_solved and max_residual < 1e-7 and max_tau_relative_to_min_demand < 1e-9)
    return {
        "input": path.name, "input_sha256": sha256(path), "solution_dump": str(solution_path),
        "cplex_status": result.get("status"), "cplex_objective": result.get("incumbent"),
        "cplex_proven_optimal": cplex_proven,
        "expected_objective": EXPECTED[path.stem], "fixed_cost_sum_f_y": open_cost,
        "objective_absolute_error": objective_error, "n_arcs": A, "n_commodities": K,
        "n_scenarios": model["n_scenarios"], "alpha": model["alpha"], "k_alpha": k_alpha,
        "sum_z": z_count, "z_feasibility_pass": z_count <= k_alpha,
        "binary_solution_max_residual": binary_residual,
        "n_active_scenarios": len(active), "n_highs_solved": len(active_checks) - len(failures),
        "n_highs_failures": len(failures), "max_tau_highs": max_tau,
        "max_tau_relative_to_min_demand": max_tau_relative_to_min_demand,
        "max_primal_residual": max_residual, "active_scenario_checks": active_checks,
        "failures": failures, "passed": passed,
        "D_min": float(np.min(demand)), "D_max": float(np.max(demand)),
        "u_min": float(np.min(capacity)), "u_max": float(np.max(capacity)),
        "y": y.tolist(), "z": z.tolist(),
    }


def main() -> None:
    STEP0.mkdir(parents=True, exist_ok=True)
    cases = []
    for stem in EXPECTED:
        path = DATA / f"{stem}.jcc"
        solution_path = STEP0 / f"{stem}_pmqm_solution.json"
        result_path = STEP0 / f"{stem}_pmqm_result.json"
        if not solution_path.is_file() or not result_path.is_file():
            raise FileNotFoundError(f"Run PMQM solution dump first for {stem}")
        cases.append(verify_solution(path, solution_path, result_path))

    diagnostic = None
    input_path = DATA / "abilene_S128.jcc"
    with tempfile.TemporaryDirectory(prefix="jcc_batch3b_numerical_") as temp:
        output_path = Path(temp) / "result.json"
        command = [str(EXE), "--input", str(input_path), "--method", "def_benders",
                   "--threads", "4", "--timelimit", "180", "--forcing", "none",
                   "--numerical-emphasis", "1", "--json-out", str(output_path)]
        started = time.perf_counter()
        try:
            process = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, timeout=225.0)
            result = json.loads(output_path.read_text(encoding="utf-8")) if output_path.is_file() else {}
            diagnostic = {"status": result.get("status", "NO_JSON"),
                          "incumbent": result.get("incumbent") if result.get("has_incumbent") else None,
                          "best_bound": result.get("best_bound"), "gap_pct": result.get("gap_pct"),
                          "total_time_s": result.get("total_time_s", time.perf_counter() - started),
                          "target_objective": EXPECTED["abilene_S128"],
                          "matches_target": (result.get("has_incumbent") and
                                             abs(float(result.get("incumbent")) - EXPECTED["abilene_S128"]) <= 1e-3),
                          "returncode": process.returncode,
                          "stdout_tail": process.stdout[-8000:], "stderr_tail": process.stderr[-8000:]}
        except subprocess.TimeoutExpired as error:
            diagnostic = {"status": "EXTERNAL_TIMEOUT", "incumbent": None,
                          "total_time_s": time.perf_counter() - started, "target_objective": 15047.0,
                          "matches_target": False, "error": "180s CPLEX diagnostic exceeded 225s watchdog",
                          "stdout_tail": str(error.stdout or "")[-8000:],
                          "stderr_tail": str(error.stderr or "")[-8000:]}

    passed = all(case["passed"] for case in cases)
    audit = {
        "ABILENE_DECOMP_VERIFIED_TRUE": passed,
        "interpretation": ("HiGHS found the dumped PMQM y/z designs strictly feasible in every active scenario."
                           if passed else "At least one PMQM y/z design failed the independent HiGHS feasibility/residual check."),
        "scipy_solver": "scipy.optimize.linprog(method='highs-ds')",
        "release_solver_sha256": sha256(EXE),
        "cases": cases,
        "cplex_auto_benders_numerical_emphasis_diagnostic": diagnostic,
    }
    atomic_json(OUT / "abilene_truth_audit.json", audit)
    print(f"ABILENE TRUTH AUDIT: pass={passed}; "
          f"max residual={max(case['max_primal_residual'] for case in cases):.3g}; "
          f"max relative tau={max(case['max_tau_relative_to_min_demand'] for case in cases):.3g}", flush=True)
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
