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
import sys
import time
import ctypes
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("JCC_SOURCE_ROOT", PROJECT.parent.parent / "jcc_snd_confirm")).resolve()
R_DIR = SOURCE / "data" / "R"
OUT_DIR = PROJECT / "data_jcc_batch1"
RESULTS = PROJECT / "results_batch1_canadr"
from scripts.export.canad_loader import parse_dow, scenarios  # noqa: E402

FAMILIES = tuple(range(4, 13))
SIZES = (256, 512, 1000)
ALPHA = 0.10
SEED = 42
CV = 0.25
RHO = 0.5
FEASIBLE_NEEDED = 900


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bind_process_to_pcores() -> None:
    if os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), ctypes.c_size_t(0x55)):
        raise OSError(ctypes.get_last_error(), "Could not bind export/precheck process to P-core mask 0x55")
    print("Exporter/precheck bound to P-core mask 0x55", flush=True)


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def source_path(family: int, variant: int) -> Path | None:
    path = R_DIR / f"r{family:02d}.{variant}.dow"
    return path if path.is_file() else None


def topology_key(inst) -> str:
    records = {
        "n_nodes": inst.n_nodes,
        "arcs": [(arc.tail, arc.head, arc.capacity) for arc in inst.arcs],
        "commodities": [(c.origin, c.destination, c.demand) for c in inst.commodities],
    }
    packed = json.dumps(records, separators=(",", ":"), sort_keys=True).encode("ascii")
    return hashlib.sha256(packed).hexdigest()


def feasibility_matrices(inst):
    n, a_count, k_count = inst.n_nodes, len(inst.arcs), len(inst.commodities)
    # For each commodity, omit its destination balance; it follows from all
    # remaining balances and conserves matrix rank.
    eq_rows, eq_cols, eq_values = [], [], []
    eq_row_for = {}
    row = 0
    for k, commodity in enumerate(inst.commodities):
        for node in range(n):
            if node == commodity.destination:
                continue
            eq_row_for[(k, node)] = row
            row += 1
    for a, arc in enumerate(inst.arcs):
        for k, commodity in enumerate(inst.commodities):
            col = a * k_count + k
            if arc.tail != commodity.destination:
                eq_rows.append(eq_row_for[(k, arc.tail)])
                eq_cols.append(col)
                eq_values.append(1.0)
            if arc.head != commodity.destination:
                eq_rows.append(eq_row_for[(k, arc.head)])
                eq_cols.append(col)
                eq_values.append(-1.0)
    a_eq = coo_matrix((eq_values, (eq_rows, eq_cols)), shape=(row, a_count * k_count)).tocsr()
    ub_rows = np.repeat(np.arange(a_count), k_count)
    ub_cols = np.arange(a_count * k_count)
    a_ub = coo_matrix((np.ones(a_count * k_count), (ub_rows, ub_cols)),
                      shape=(a_count, a_count * k_count)).tocsr()
    b_ub = np.asarray([arc.capacity for arc in inst.arcs], dtype=float)
    return a_eq, a_ub, b_ub, eq_row_for


def check_scenarios(inst, demand: np.ndarray, matrices) -> dict:
    a_eq, a_ub, b_ub, eq_row_for = matrices
    n, k_count = inst.n_nodes, len(inst.commodities)
    objective = np.zeros(a_eq.shape[1], dtype=float)
    bounds = (0.0, None)
    feasible_indices: list[int] = []
    status_counts: dict[str, int] = {}
    started = time.perf_counter()
    total = len(demand)
    for s, vector in enumerate(demand):
        b_eq = np.zeros(a_eq.shape[0], dtype=float)
        for k, commodity in enumerate(inst.commodities):
            b_eq[eq_row_for[(k, commodity.origin)]] = float(vector[k])
        result = linprog(objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                         bounds=bounds, method="highs-ds",
                         options={"presolve": True})
        key = f"{result.status}:{result.message.splitlines()[0][:90]}"
        status_counts[key] = status_counts.get(key, 0) + 1
        if result.success:
            feasible_indices.append(s)
        if (s + 1) % 100 == 0 or s + 1 == total:
            print(f"  precheck {s + 1}/{total}: feasible={len(feasible_indices)} "
                  f"elapsed={time.perf_counter() - started:.1f}s", flush=True)
    return {
        "scenario_count": total,
        "feasible_count": len(feasible_indices),
        "feasible_ratio": len(feasible_indices) / total if total else 0.0,
        "feasible_indices_1based": [index + 1 for index in feasible_indices],
        "status_counts": status_counts,
        "elapsed_s": time.perf_counter() - started,
    }


def precheck_topology(inst, cache: dict) -> dict:
    key = topology_key(inst)
    if key in cache:
        result = dict(cache[key])
        result["reused_topology_check"] = True
        return result
    payload = scenarios(inst, 1000, seed=SEED, rho=RHO, cv=CV)
    demand = np.asarray(payload["demand"], dtype=float)
    totals = demand.sum(axis=1)
    order = np.argsort(-totals, kind="stable")
    pressure = [int(index) for index in order[:10]] + [int(order[100])]
    print(f"  checking all 1000 scenarios for {inst.name}; "
          f"top-demand indices={[i + 1 for i in order[:10]]}, rank101={int(order[100]) + 1}", flush=True)
    checked = check_scenarios(inst, demand, feasibility_matrices(inst))
    checked["top_10_total_demand_indices_1based"] = [int(i + 1) for i in order[:10]]
    checked["rank_101_total_demand_index_1based"] = int(order[100]) + 1
    checked["top_10_all_feasible"] = all(i in set(checked["feasible_indices_1based"]) for i in
                                         checked["top_10_total_demand_indices_1based"])
    checked["rank_101_feasible"] = checked["rank_101_total_demand_index_1based"] in set(
        checked["feasible_indices_1based"])
    checked["reused_topology_check"] = False
    cache[key] = dict(checked)
    return checked


def write_jcc(destination: Path, source: Path, inst, demand: np.ndarray) -> str:
    lines = [f"JCC_V1 {source.stem} {inst.n_nodes} {len(inst.arcs)} "
             f"{len(inst.commodities)} {demand.shape[0]} {ALPHA:.1f} {SEED}", "ARCS"]
    for arc in inst.arcs:
        lines.append(f"{arc.tail} {arc.head} {arc.fixed_cost:.15g} {arc.capacity:.15g}")
    lines.append("COMMODITIES")
    for commodity in inst.commodities:
        lines.append(f"{commodity.origin} {commodity.destination} {commodity.demand:.15g}")
    lines.append("SCENARIOS")
    probability = 1.0 / demand.shape[0]
    for scenario in demand:
        lines.append(" ".join([f"{probability:.15g}"] + [f"{float(value):.15g}" for value in scenario]))
    encoded = ("\n".join(lines) + "\n").encode("ascii")
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if destination.read_bytes() != encoded:
            raise RuntimeError(f"Refusing to replace non-identical existing export: {destination}")
    else:
        temporary = destination.with_name(destination.name + ".tmp")
        temporary.write_bytes(encoded)
        os.replace(temporary, destination)
    return hashlib.sha256(encoded).hexdigest()


def main() -> None:
    bind_process_to_pcores()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    topology_cache: dict[str, dict] = {}
    chosen: dict[int, list[tuple[Path, dict, str]]] = {}
    candidate_audit = []

    for family in FAMILIES:
        candidates = [7, 9, 8, 6, 5]
        selected: list[tuple[Path, dict, str]] = []
        tried: set[str] = set()
        # Keep .7 as the first preferred topology. If it is missing or fails
        # the strict all-open chance-feasibility gate, move down the ladder.
        for requested in (7, 9, 8, 6, 5):
            if len(selected) == 2:
                break
            path = source_path(family, requested)
            if path is None or path.name in tried:
                continue
            tried.add(path.name)
            inst = parse_dow(path)
            precheck = precheck_topology(inst, topology_cache)
            passed = precheck["feasible_count"] >= FEASIBLE_NEEDED
            candidate_audit.append({
                "family": f"R{family:02d}", "requested_variant": requested,
                "source_file": path.name, "source_sha256": sha256(path),
                "dimensions": [inst.n_nodes, len(inst.arcs), len(inst.commodities)],
                "precheck": precheck, "selected": passed,
            })
            print(f"{path.name}: full-open feasible {precheck['feasible_count']}/1000 "
                  f"({'PASS' if passed else 'FAIL'})", flush=True)
            if passed:
                selected.append((path, inst, "preferred .7" if requested == 7 else
                                 ("preferred .9" if requested == 9 else f"fallback .{requested}")))
        if len(selected) != 2:
            failure = {
                "error": f"R{family:02d}: found only {len(selected)} feasible eligible variants",
                "candidate_audit": candidate_audit,
            }
            atomic_json(RESULTS / "batch1_manifest.json", failure)
            raise RuntimeError(failure["error"])
        chosen[family] = selected

    manifest = {
        "benchmark": "Canad-R Batch 1",
        "scenario_protocol": {"seed": SEED, "cv": CV, "rho": RHO, "alpha": ALPHA,
                               "scenario_counts": list(SIZES)},
        "feasibility_precheck": {
            "solver": "scipy.optimize.linprog(method='highs-ds')",
            "opened_network": "all arc decisions fixed to one",
            "criterion": f"at least {FEASIBLE_NEEDED}/1000 scenarios feasible",
            "per_scenario_model": "continuous multicommodity flow with original arc capacities",
        },
        "topologies": [],
        "instances": [],
        "candidate_audit": candidate_audit,
    }
    for family in FAMILIES:
        for source, inst, selection_reason in chosen[family]:
            source_hash = sha256(source)
            top_check = next(item["precheck"] for item in candidate_audit
                             if item["source_file"] == source.name and item["source_sha256"] == source_hash)
            topology_record = {
                "family": f"R{family:02d}", "source_file": source.name,
                "selection_reason": selection_reason, "source_sha256": source_hash,
                "dimensions_V_A_K": [inst.n_nodes, len(inst.arcs), len(inst.commodities)],
                "full_open_feasible_scenarios": top_check["feasible_count"],
                "full_open_feasible_ratio": top_check["feasible_ratio"],
                "precheck_top_10_all_feasible": top_check["top_10_all_feasible"],
                "precheck_rank_101_feasible": top_check["rank_101_feasible"],
                "precheck_detail": top_check,
            }
            manifest["topologies"].append(topology_record)
            for count in SIZES:
                payload = scenarios(inst, count, seed=SEED, rho=RHO, cv=CV)
                demand = np.asarray(payload["demand"], dtype=float)
                out_name = f"{source.stem.replace('.', '_')}_S{count}.jcc"
                destination = OUT_DIR / out_name
                export_hash = write_jcc(destination, source, inst, demand)
                manifest["instances"].append({
                    "family": f"R{family:02d}", "topology": source.stem,
                    "instance": out_name, "n_nodes": inst.n_nodes,
                    "n_arcs": len(inst.arcs), "n_commodities": len(inst.commodities),
                    "n_scenarios": count, "alpha": ALPHA, "seed": SEED,
                    "cv": CV, "rho": RHO, "source_file": source.name,
                    "source_sha256": source_hash, "jcc_sha256": export_hash,
                })
                print(f"exported {out_name}: V/A/K={inst.n_nodes}/{len(inst.arcs)}/"
                      f"{len(inst.commodities)} sha256={export_hash}", flush=True)
    if len(manifest["topologies"]) != 18 or len(manifest["instances"]) != 54:
        raise RuntimeError("Expected exactly 18 selected topologies and 54 JCC instances")
    atomic_json(RESULTS / "batch1_manifest.json", manifest)
    print(f"EXPORT COMPLETE: {len(manifest['topologies'])} topologies, "
          f"{len(manifest['instances'])} JCC instances", flush=True)


if __name__ == "__main__":
    main()
