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
DATA_SNDLIB = PROJECT / "data_sndlib"
DATA_BATCH1 = PROJECT / "data_jcc_batch1"
DATA_BATCH2 = PROJECT / "data_jcc_batch2_sndlib"
DATA_OUT = PROJECT / "data_jcc_batch3b"
RESULTS = PROJECT / "results_batch3b"
AUDIT_PATH = RESULTS / "abilene_truth_audit.json"
OUT_MANIFEST = RESULTS / "batch3b_data_manifest.json"
SEED = 42
CV = 0.25
RHO_BASE = 0.5
ALPHA_BASE = 0.10
sys.path.insert(0, str(PROJECT / "scripts"))
from scripts.export.sndlib_common import make_instance, parse_network, sha256  # noqa: E402
from scripts.export.canad_loader import parse_dow, scenarios  # noqa: E402

SCALING_SPECS = {
    "r07.7": {128: ("new", "R", "r07.7.dow"), 256: ("reuse", "B1", "r07_7_S256.jcc"),
              512: ("reuse", "B1", "r07_7_S512.jcc"), 1000: ("reuse", "B1", "r07_7_S1000.jcc"),
              2000: ("new", "R", "r07.7.dow")},
    "r10.7": {128: ("new", "R", "r10.7.dow"), 256: ("reuse", "B1", "r10_7_S256.jcc"),
              512: ("reuse", "B1", "r10_7_S512.jcc"), 1000: ("reuse", "B1", "r10_7_S1000.jcc"),
              2000: ("new", "R", "r10.7.dow")},
    "abilene": {128: ("reuse", "B2", "abilene_S128.jcc"), 256: ("reuse", "B2", "abilene_S256.jcc"),
                512: ("reuse", "B2", "abilene_S512.jcc"), 1000: ("new", "SND", "abilene.txt"),
                2000: ("new", "SND", "abilene.txt")},
    "nobel-us": {128: ("reuse", "B2", "nobel_us_S128.jcc"), 256: ("reuse", "B2", "nobel_us_S256.jcc"),
                 512: ("reuse", "B2", "nobel_us_S512.jcc"), 1000: ("new", "SND", "nobel-us.txt"),
                 2000: ("new", "SND", "nobel-us.txt")},
}


def bind_process_to_pcores() -> None:
    if os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), ctypes.c_size_t(0x55)):
        raise OSError(ctypes.get_last_error(), "Could not bind preparation process to P-core mask 0x55")


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def safe_write(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != content:
            raise RuntimeError(f"Refusing to overwrite non-identical Batch3B data {path}")
    else:
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(content)
        os.replace(temporary, path)
    return hashlib.sha256(content).hexdigest()


def write_jcc(path: Path, name: str, n_nodes: int, arcs, commodities, demand: np.ndarray,
              alpha: float, seed: int = SEED) -> str:
    count = int(demand.shape[0])
    lines = [f"JCC_V1 {name} {n_nodes} {len(arcs)} {len(commodities)} {count} {alpha:.15g} {seed}", "ARCS"]
    for arc in arcs:
        lines.append(f"{arc[0]} {arc[1]} {arc[2]:.15g} {arc[3]:.15g}")
    lines.append("COMMODITIES")
    for commodity in commodities:
        lines.append(f"{commodity[0]} {commodity[1]} {commodity[2]:.15g}")
    lines.append("SCENARIOS")
    probability = 1.0 / count
    for scenario in demand:
        lines.append(" ".join([f"{probability:.15g}"] + [f"{float(value):.15g}" for value in scenario]))
    return safe_write(path, ("\n".join(lines) + "\n").encode("ascii"))


def write_canad(path: Path, source: Path, instance, demand: np.ndarray, alpha: float) -> str:
    arcs = [(arc.tail, arc.head, arc.fixed_cost, arc.capacity) for arc in instance.arcs]
    commodities = [(item.origin, item.destination, item.demand) for item in instance.commodities]
    return write_jcc(path, source.stem, instance.n_nodes, arcs, commodities, demand, alpha)


def write_sndlib(path: Path, source: Path, network, demand: np.ndarray,
                 kappa: float, alpha: float) -> str:
    arcs = [(arc.tail, arc.head, arc.fixed_cost, arc.capacity * kappa) for arc in network.arcs]
    commodities = [(item.origin, item.destination, item.demand) for item in network.commodities]
    return write_jcc(path, network.name, len(network.node_names), arcs, commodities, demand, alpha)


def full_open_feasibility(n_nodes: int, arcs: list[tuple], commodities: list[tuple], demand: np.ndarray,
                          context: str, alpha: float = ALPHA_BASE) -> dict:
    A, K = len(arcs), len(commodities)
    row_for = {(k, node): k * n_nodes + node for k in range(K) for node in range(n_nodes)}
    eq_rows, eq_cols, eq_values = [], [], []
    for a, (tail, head, _, _) in enumerate(arcs):
        for k in range(K):
            col = a * K + k
            eq_rows.extend((row_for[(k, tail)], row_for[(k, head)]))
            eq_cols.extend((col, col)); eq_values.extend((1.0, -1.0))
    a_eq = coo_matrix((eq_values, (eq_rows, eq_cols)), shape=(n_nodes * K, A * K)).tocsr()
    ub_rows = np.repeat(np.arange(A), K)
    ub_cols = np.arange(A * K)
    a_ub = coo_matrix((np.ones(A * K), (ub_rows, ub_cols)), shape=(A, A * K)).tocsr()
    b_ub = np.asarray([arc[3] for arc in arcs], dtype=float)
    objective = np.zeros(A * K, dtype=float)
    feasible_count = 0
    failures = []
    for s, vector in enumerate(demand):
        b_eq = np.zeros(n_nodes * K, dtype=float)
        for k, (origin, destination, _) in enumerate(commodities):
            b_eq[row_for[(k, origin)]] = float(vector[k])
            b_eq[row_for[(k, destination)]] = -float(vector[k])
        result = linprog(objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                         bounds=(0.0, None), method="highs-ds", options={"presolve": True})
        if result.success:
            feasible_count += 1
        else:
            failures.append({"scenario_1based": s + 1, "status": result.status, "message": result.message})
        if (s + 1) % 100 == 0 or s + 1 == len(demand):
            print(f"[FEAS] {context} {s+1}/{len(demand)} feasible={feasible_count}", flush=True)
    alpha_count = int(np.floor(alpha * len(demand)))
    return {"n_scenarios": len(demand), "k_alpha": alpha_count,
            "required_feasible": len(demand) - alpha_count,
            "feasible_count": feasible_count,
            "feasible_ratio": feasible_count / len(demand),
            "pass": feasible_count >= len(demand) - alpha_count,
            "infeasible_scenarios": failures}


def main() -> None:
    bind_process_to_pcores()
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if not audit.get("ABILENE_DECOMP_VERIFIED_TRUE"):
        raise RuntimeError("Independent Abilene truth audit failed; module preparation is blocked")
    DATA_OUT.mkdir(parents=True, exist_ok=True)
    (DATA_OUT / "scaling_s").mkdir(parents=True, exist_ok=True)
    (DATA_OUT / "sensitivity").mkdir(parents=True, exist_ok=True)
    manifest = {"solver_sha256": audit["release_solver_sha256"],
                "abilene_truth_audit": str(AUDIT_PATH), "scenario_protocol": {"seed": SEED, "cv": CV},
                "scaling_s": [], "sensitivity": []}

    batch1_csv = PROJECT / "results_batch1_canadr" / "batch1_raw_results.csv"
    batch2_manifest = json.loads((PROJECT / "results_batch2_sndlib" / "batch2_manifest.json").read_text(encoding="utf-8"))
    snd_networks = batch2_manifest["networks"]
    for name, scenario_map in SCALING_SPECS.items():
        for count, (kind, source_group, file_name) in scenario_map.items():
            if kind == "reuse":
                if source_group == "B1":
                    source = PROJECT / "data_jcc_batch1" / file_name
                else:
                    source = PROJECT / "data_jcc_batch2_sndlib" / file_name
                manifest["scaling_s"].append({"network": name, "n_scenarios": count,
                    "instance": file_name, "data_path": str(source), "reused": True,
                    "jcc_sha256": sha256(source)})
                continue

            if source_group == "R":
                source = R_DIR / file_name
                instance = parse_dow(source)
                demand = np.asarray(scenarios(instance, count, seed=SEED, rho=RHO_BASE, cv=CV)["demand"], dtype=float)
                output_name = f"{name.replace('.', '_')}_S{count}.jcc"
                output = DATA_OUT / "scaling_s" / output_name
                digest = write_canad(output, source, instance, demand, ALPHA_BASE)
                n_nodes, n_arcs, n_commodities = instance.n_nodes, len(instance.arcs), len(instance.commodities)
                source_hash = sha256(source)
                precheck = None
                if count == 2000:
                    arcs = [(arc.tail, arc.head, arc.fixed_cost, arc.capacity) for arc in instance.arcs]
                    commodities = [(item.origin, item.destination, item.demand) for item in instance.commodities]
                    precheck = full_open_feasibility(n_nodes, arcs, commodities, demand, output_name)
            else:
                source = DATA_SNDLIB / file_name
                network = parse_network(source, name)
                kappa = float(snd_networks[name]["kappa"])
                instance = make_instance(network)
                demand = np.asarray(scenarios(instance, count, seed=SEED, rho=RHO_BASE, cv=CV)["demand"], dtype=float)
                output_name = f"{name.replace('-', '_')}_S{count}.jcc"
                output = DATA_OUT / "scaling_s" / output_name
                digest = write_sndlib(output, source, network, demand, kappa, ALPHA_BASE)
                n_nodes, n_arcs, n_commodities = len(network.node_names), len(network.arcs), len(network.commodities)
                source_hash = sha256(source)
                precheck = None
                if count == 2000:
                    arcs = [(arc.tail, arc.head, arc.fixed_cost, arc.capacity * kappa) for arc in network.arcs]
                    commodities = [(item.origin, item.destination, item.demand) for item in network.commodities]
                    precheck = full_open_feasibility(n_nodes, arcs, commodities, demand, output_name)
            if precheck is not None and not precheck["pass"]:
                print(f"[WARNING] {output_name} full-open feasible={precheck['feasible_count']}/2000 "
                      f"required={precheck['required_feasible']}", flush=True)
            manifest["scaling_s"].append({"network": name, "n_scenarios": count,
                "instance": output_name, "data_path": str(output), "reused": False,
                "source_file": source.name, "source_sha256": source_hash,
                "jcc_sha256": digest, "n_nodes": n_nodes, "n_arcs": n_arcs,
                "n_commodities": n_commodities, "kappa": kappa if source_group == "SND" else None,
                "full_open_precheck": precheck})
            print(f"[SCALE EXPORT] {output_name} {n_nodes}/{n_arcs}/{n_commodities} sha256={digest}", flush=True)

    # SNDlib sensitivity grid: a common D_512 prefix for rho=.5 preserves Batch 2's S=256 rows.
    alpha_levels = (0.02, 0.05, 0.10, 0.15, 0.20)
    rho_levels = (0.0, 0.5, 0.8)
    for name in ("polska", "abilene", "nobel-us"):
        source = DATA_SNDLIB / ("nobel-us.txt" if name == "nobel-us" else f"{name}.txt")
        network = parse_network(source, name)
        instance = make_instance(network)
        kappa = float(snd_networks[name]["kappa"])
        for rho in rho_levels:
            if rho == 0.5:
                d_matrix = np.asarray(scenarios(instance, 512, seed=SEED, rho=rho, cv=CV)["demand"], dtype=float)[:256]
            else:
                d_matrix = np.asarray(scenarios(instance, 256, seed=SEED, rho=rho, cv=CV)["demand"], dtype=float)
            for alpha in alpha_levels:
                reused = alpha == 0.10 and rho == 0.5
                if reused:
                    filename = {"nobel-us": "nobel_us_S256.jcc"}.get(name, f"{name}_S256.jcc")
                    path = DATA_BATCH2 / filename
                    digest = sha256(path)
                    precheck = None
                else:
                    atag = f"{int(round(alpha * 100)):03d}"
                    rtag = f"{int(round(rho * 100)):03d}"
                    filename = f"{name.replace('-', '_')}_S256_alpha{atag}_rho{rtag}.jcc"
                    path = DATA_OUT / "sensitivity" / filename
                    digest = write_sndlib(path, source, network, d_matrix, kappa, alpha)
                    precheck = None
                    if alpha == 0.02 and rho == 0.8:
                        arcs = [(arc.tail, arc.head, arc.fixed_cost, arc.capacity * kappa) for arc in network.arcs]
                        commodities = [(item.origin, item.destination, item.demand) for item in network.commodities]
                        precheck = full_open_feasibility(len(network.node_names), arcs, commodities,
                                                         d_matrix, filename, alpha)
                manifest["sensitivity"].append({"network": name, "n_scenarios": 256,
                    "alpha": alpha, "rho": rho, "instance": filename, "data_path": str(path),
                    "reused_batch2": reused, "source_file": source.name,
                    "source_sha256": sha256(source), "jcc_sha256": digest, "kappa": kappa,
                    "full_open_precheck": precheck})

    # Canad-R r07 parameter points for the Table 6B cross-algorithm comparison.
    source = R_DIR / "r07.7.dow"
    instance = parse_dow(source)
    r07_extremes = ((0.05, 0.5), (0.20, 0.5), (0.10, 0.0), (0.10, 0.8))
    for alpha, rho in r07_extremes:
        atag, rtag = f"{int(round(alpha * 100)):03d}", f"{int(round(rho * 100)):03d}"
        filename = f"r07_7_S256_alpha{atag}_rho{rtag}.jcc"
        path = DATA_OUT / "sensitivity" / filename
        demand = np.asarray(scenarios(instance, 256, seed=SEED, rho=rho, cv=CV)["demand"], dtype=float)
        digest = write_canad(path, source, instance, demand, alpha)
        arcs = [(arc.tail, arc.head, arc.fixed_cost, arc.capacity) for arc in instance.arcs]
        commodities = [(item.origin, item.destination, item.demand) for item in instance.commodities]
        precheck = full_open_feasibility(instance.n_nodes, arcs, commodities, demand, filename, alpha)
        manifest["sensitivity"].append({"network": "r07", "n_scenarios": 256,
            "alpha": alpha, "rho": rho, "instance": filename, "data_path": str(path),
            "reused_batch1": False, "source_file": source.name, "source_sha256": sha256(source),
            "jcc_sha256": digest, "kappa": 1.0, "full_open_precheck": precheck})

    atomic_json(OUT_MANIFEST, manifest)
    print(f"BATCH3B INPUT PREP COMPLETE: scaling={len(manifest['scaling_s'])} "
          f"sensitivity={len(manifest['sensitivity'])}", flush=True)


if __name__ == "__main__":
    main()
