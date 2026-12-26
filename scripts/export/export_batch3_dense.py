from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

PROJECT = Path(__file__).resolve().parents[2]
SOURCE = Path(os.environ.get("JCC_SOURCE_ROOT", PROJECT.parent.parent / "jcc_snd_confirm")).resolve()
R_DIR = SOURCE / "data" / "R"
C_DIR = SOURCE / "data" / "C"
DATA_OUT = PROJECT / "data_jcc_batch3_dense"
RESULTS = PROJECT / "results_batch3a"
MANIFEST_PATH = RESULTS / "batch3a_manifest.json"
from scripts.export.canad_loader import parse_dow, scenarios  # noqa: E402

SEED = 42
CV = 0.25
RHO = 0.5
ALPHA = 0.10
REQUESTS = (
    ("r13_7_S128", "R", "r13", 7, 128),
    ("r13_7_S256", "R", "r13", 7, 256),
    ("r14_7_S128", "R", "r14", 7, 128),
    ("r15_7_S128", "R", "r15", 7, 128),
    ("c33_S128", "C", "c33", None, 128),
    ("c33_S256", "C", "c33", None, 256),
    ("c35_S128", "C", "c35", None, 128),
    ("c36_S128", "C", "c36", None, 128),
)


def bind_process_to_pcores() -> None:
    if os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), ctypes.c_size_t(0x55)):
        raise OSError(ctypes.get_last_error(), "Could not bind dense-export process to P-core mask 0x55")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def feasibility_matrix(instance):
    n, a_count, k_count = instance.n_nodes, len(instance.arcs), len(instance.commodities)
    row_for = {}
    row = 0
    for k, commodity in enumerate(instance.commodities):
        for node in range(n):
            if node != commodity.destination:
                row_for[(k, node)] = row
                row += 1
    eq_rows, eq_cols, eq_data = [], [], []
    for a, arc in enumerate(instance.arcs):
        for k, commodity in enumerate(instance.commodities):
            col = a * k_count + k
            if arc.tail != commodity.destination:
                eq_rows.append(row_for[(k, arc.tail)]); eq_cols.append(col); eq_data.append(1.0)
            if arc.head != commodity.destination:
                eq_rows.append(row_for[(k, arc.head)]); eq_cols.append(col); eq_data.append(-1.0)
    a_eq = coo_matrix((eq_data, (eq_rows, eq_cols)), shape=(row, a_count * k_count)).tocsr()
    ub_rows = np.repeat(np.arange(a_count), k_count)
    ub_cols = np.arange(a_count * k_count)
    a_ub = coo_matrix((np.ones(a_count * k_count), (ub_rows, ub_cols)),
                      shape=(a_count, a_count * k_count)).tocsr()
    b_ub = np.asarray([arc.capacity for arc in instance.arcs], dtype=float)
    return a_eq, a_ub, b_ub, row_for


def count_full_open_feasible(instance, demand: np.ndarray, context: str) -> dict:
    a_eq, a_ub, b_ub, row_for = feasibility_matrix(instance)
    objective = np.zeros(a_eq.shape[1], dtype=float)
    feasible = []
    statuses = {}
    for scenario_id, vector in enumerate(demand):
        b_eq = np.zeros(a_eq.shape[0], dtype=float)
        for k, commodity in enumerate(instance.commodities):
            b_eq[row_for[(k, commodity.origin)]] = float(vector[k])
        result = linprog(objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                         bounds=(0.0, None), method="highs-ds", options={"presolve": True})
        key = f"{result.status}:{result.message.splitlines()[0][:80]}"
        statuses[key] = statuses.get(key, 0) + 1
        if result.success:
            feasible.append(scenario_id + 1)
        if (scenario_id + 1) % 32 == 0 or scenario_id + 1 == len(demand):
            print(f"[PRECHECK] {context} {scenario_id + 1}/{len(demand)} "
                  f"feasible={len(feasible)}", flush=True)
    alpha_count = int(np.floor(ALPHA * len(demand)))
    needed = len(demand) - alpha_count
    return {"scenario_count": int(len(demand)), "k_alpha": alpha_count,
            "required_feasible": needed, "feasible_count": len(feasible),
            "feasible_ratio": len(feasible) / len(demand),
            "full_open_feasible": len(feasible) >= needed,
            "feasible_scenario_indices_1based": feasible, "status_counts": statuses}


def write_instance(path: Path, source: Path, instance, demand: np.ndarray) -> str:
    count = int(demand.shape[0])
    lines = [f"JCC_V1 {source.stem} {instance.n_nodes} {len(instance.arcs)} "
             f"{len(instance.commodities)} {count} {ALPHA:.1f} {SEED}", "ARCS"]
    for arc in instance.arcs:
        lines.append(f"{arc.tail} {arc.head} {arc.fixed_cost:.15g} {arc.capacity:.15g}")
    lines.append("COMMODITIES")
    for commodity in instance.commodities:
        lines.append(f"{commodity.origin} {commodity.destination} {commodity.demand:.15g}")
    lines.append("SCENARIOS")
    probability = 1.0 / count
    for scenario in demand:
        lines.append(" ".join([f"{probability:.15g}"] + [f"{float(value):.15g}" for value in scenario]))
    content = ("\n".join(lines) + "\n").encode("ascii")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"Refusing to replace non-identical dense export {path}")
    else:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(content)
        os.replace(temporary, path)
    return hashlib.sha256(content).hexdigest()


def candidates_for(folder: str, family: str, variant: int | None) -> list[Path]:
    root = R_DIR if folder == "R" else C_DIR
    if folder == "R":
        exact = root / f"{family}.{variant}.dow"
        return [exact] if exact.is_file() else []
    if family != "c36":
        exact = root / f"{family}.dow"
        return [exact] if exact.is_file() else []
    return [root / f"c{number}.dow" for number in (36, 37, 38, 39)
            if (root / f"c{number}.dow").is_file()]


def main() -> None:
    bind_process_to_pcores()
    audit_path = RESULTS / "batch3a_regression_audit.json"
    if not audit_path.is_file():
        raise RuntimeError("Run the four regression gates before dense export")
    regression = json.loads(audit_path.read_text(encoding="utf-8"))
    if not regression.get("all_passed"):
        raise RuntimeError("Regression gate did not pass; dense export is blocked")
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    exported = []
    for case_label, folder, family, variant, count in REQUESTS:
        selected = None
        precheck_history = []
        for source in candidates_for(folder, family, variant):
            instance = parse_dow(source)
            demand = np.asarray(scenarios(instance, count, seed=SEED, rho=RHO, cv=CV)["demand"], dtype=float)
            if demand.shape != (count, len(instance.commodities)):
                raise RuntimeError(f"Scenario shape mismatch for {source.name}")
            precheck = count_full_open_feasible(instance, demand, f"{case_label} from {source.name}")
            precheck_history.append({"source_file": source.name, "source_sha256": sha256(source),
                                     "dimensions": [instance.n_nodes, len(instance.arcs), len(instance.commodities)],
                                     "precheck": precheck})
            print(f"[CANDIDATE] {case_label} source={source.name} "
                  f"V/A/K={instance.n_nodes}/{len(instance.arcs)}/{len(instance.commodities)} "
                  f"feasible={precheck['feasible_count']}/{count} pass={precheck['full_open_feasible']}", flush=True)
            if precheck["full_open_feasible"]:
                selected = (source, instance, demand, precheck)
                break
            if not (folder == "C" and family == "c36"):
                break
        if selected is None:
            raise RuntimeError(f"No feasible full-open source selected for {case_label}: {precheck_history}")
        source, instance, demand, precheck = selected
        output_name = f"{case_label}.jcc"
        output = DATA_OUT / output_name
        output_hash = write_instance(output, source, instance, demand)
        exported.append({
            "case_label": case_label, "instance": output_name, "source_file": source.name,
            "source_sha256": sha256(source), "jcc_sha256": output_hash,
            "n_nodes": instance.n_nodes, "n_arcs": len(instance.arcs),
            "n_commodities": len(instance.commodities), "n_scenarios": count,
            "alpha": ALPHA, "seed": SEED, "cv": CV, "rho": RHO,
            "capacity_policy": "original .dow capacities and fixed costs; no scaling",
            "precheck": precheck, "candidate_precheck_history": precheck_history,
        })
        print(f"[EXPORTED] {output_name} source={source.name} sha256={output_hash}", flush=True)

    if len(exported) != 8:
        raise RuntimeError(f"Expected 8 dense cases, exported {len(exported)}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else {}
    manifest["dense_cases"] = exported
    atomic_json(MANIFEST_PATH, manifest)
    print("DENSE EXPORT COMPLETE: 8 cases passed full-open feasibility", flush=True)


if __name__ == "__main__":
    main()
