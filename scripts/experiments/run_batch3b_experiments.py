from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

import csv
import hashlib
import json
import math
import os
import subprocess
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
DATA_BATCH1 = PROJECT / "data_jcc_batch1"
DATA_BATCH2 = PROJECT / "data_jcc_batch2_sndlib"
DATA_BATCH3B = PROJECT / "data_jcc_batch3b"
RESULTS = PROJECT / "results_batch3b"
RUNS = RESULTS / "runs"
DATA_MANIFEST = RESULTS / "batch3b_data_manifest.json"
AUDIT_PATH = RESULTS / "abilene_truth_audit.json"
LIMIT = 900.0
METHOD_IDS = ("wouda24", "luedtke14_base", "pmqm_frozen")
CSV_COLUMNS = (
    "module", "study", "level", "case_label", "instance", "network", "source_suite",
    "n_nodes", "n_arcs", "n_commodities", "n_scenarios", "alpha", "rho", "method", "method_id",
    "threads", "reused", "source_json", "root_lp_base", "root_lp_final", "root_warm_s", "bc_time_s",
    "total_time_s", "bc_nodes", "flowmis_lp_calls", "avg_flowmis_lp_ms", "mqm_q_cuts", "mqm_mix_cuts",
    "final_status", "final_best_bound", "final_incumbent", "final_gap_pct", "open_arcs_ratio", "error",
)
EXPECTED_HASH = None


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


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name, "") for name in CSV_COLUMNS})
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def dimensions(path: Path) -> tuple[int, int, int, int]:
    parts = path.read_text(encoding="ascii").splitlines()[0].split()
    if len(parts) != 8 or parts[0] != "JCC_V1":
        raise ValueError(f"Malformed JCC header {path}")
    return tuple(map(int, parts[2:6]))


def flags_for(method_id: str, flavor: str = "base") -> list[str]:
    common = ["--forcing", "none", "--relax-depth", "-1"]
    if method_id == "wouda24":
        return common + ["--conditional-mean", "0", "--root-mqm-warmup", "0", "--ray-pool", "0",
                         "--truncation", "0", "--node-cuts", "0", "--prefix-lifting", "1"]
    if method_id == "luedtke14_base" or flavor == "l1b":
        return common + ["--conditional-mean", "0", "--root-mqm-warmup", "0", "--ray-pool", "0",
                         "--truncation", "0", "--node-cuts", "0",
                         "--prefix-lifting", "1" if flavor == "l1b" else "0"]
    if flavor == "l2":
        return common + ["--conditional-mean", "0", "--root-mqm-warmup", "0", "--ray-pool", "0",
                         "--truncation", "1", "--node-cuts", "0", "--prefix-lifting", "1"]
    if flavor == "l3":
        return common + ["--conditional-mean", "1", "--root-mqm-warmup", "0", "--ray-pool", "0",
                         "--truncation", "1", "--node-cuts", "1", "--prefix-lifting", "1"]
    if flavor == "l5":
        return common + ["--conditional-mean", "1", "--root-mqm-warmup", "1", "--ray-pool", "1",
                         "--truncation", "1", "--node-cuts", "1", "--prefix-lifting", "1"]
    return common + ["--conditional-mean", "1", "--root-mqm-warmup", "1", "--ray-pool", "0",
                     "--truncation", "1", "--node-cuts", "1", "--prefix-lifting", "1"]


def cli_method(method_id: str) -> str:
    return {"wouda24": "wouda24", "luedtke14_base": "luedtke_raw",
            "pmqm_frozen": "par_mqm_full"}[method_id]


def method_output_path(method_id: str, instance: str, suite: str) -> Path:
    stem = Path(instance).stem
    if suite == "batch1_canadr":
        return PROJECT / "results_batch1_canadr" / "runs" / f"{stem}__{method_id}.json"
    if suite == "batch2_sndlib":
        return PROJECT / "results_batch2_sndlib" / "runs" / f"{stem}__{method_id}.json"
    raise ValueError(suite)


def cache_path(key: str) -> Path:
    return RUNS / f"{key}.json"


def load_cache(key: str, metadata: dict) -> dict | None:
    path = cache_path(key)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("_batch3b") == metadata and isinstance(value.get("solver_result"), dict):
            return value
    except (OSError, ValueError, TypeError):
        pass
    return None


def row_from(record: dict, payload: dict, metadata: dict) -> dict:
    result = payload["solver_result"]
    has_incumbent = bool(result.get("has_incumbent", False))
    return {
        **{key: record.get(key) for key in ("module", "study", "level", "case_label", "instance", "network",
            "source_suite", "n_nodes", "n_arcs", "n_commodities", "n_scenarios", "alpha", "rho")},
        "method": record["method"], "method_id": record["method_id"], "threads": metadata["threads"],
        "reused": metadata.get("reused", False), "source_json": metadata.get("source_json", ""),
        "root_lp_base": result.get("root_lp_base"), "root_lp_final": result.get("root_lp_final"),
        "root_warm_s": result.get("root_warm_s"), "bc_time_s": result.get("bc_time_s"),
        "total_time_s": result.get("total_time_s"), "bc_nodes": result.get("bc_nodes"),
        "flowmis_lp_calls": result.get("flowmis_lp_calls"), "avg_flowmis_lp_ms": result.get("avg_flowmis_lp_ms"),
        "mqm_q_cuts": result.get("mqm_q_cuts"), "mqm_mix_cuts": result.get("mqm_mix_cuts"),
        "final_status": result.get("status", "NO_JSON"), "final_best_bound": result.get("best_bound"),
        "final_incumbent": result.get("incumbent") if has_incumbent else None,
        "final_gap_pct": result.get("gap_pct") if has_incumbent else None,
        "open_arcs_ratio": result.get("open_arcs_ratio") if has_incumbent else None,
        "error": result.get("error", ""),
    }


def reuse_old(record: dict, key: str, method_id: str, suite: str, solver_hash: str) -> tuple[dict, dict]:
    path = method_output_path(method_id, record["instance"], suite)
    old = json.loads(path.read_text(encoding="utf-8"))
    result = old.get("solver_result")
    if not isinstance(result, dict):
        raise RuntimeError(f"Historical result JSON has no solver result: {path}")
    input_path = record["input_path"]
    metadata = {"module": record["module"], "case_label": record["case_label"],
                "instance": record["instance"], "method": record["method"],
                "method_id": method_id, "solver_sha256": solver_hash,
                "input_sha256": sha256(input_path), "threads": record.get("threads", 4),
                "timelimit_s": 900.0, "reused": True, "source_json": str(path)}
    payload = {"_batch3b": metadata, "solver_result": result, "reused_from": str(path)}
    atomic_json(cache_path(key), payload)
    return payload, metadata


def execute_new(record: dict, key: str, method_id: str, solver_hash: str) -> tuple[dict, dict]:
    input_path = record["input_path"]
    flags = record["flags"]
    threads = int(record.get("threads", 4))
    metadata = {"module": record["module"], "case_label": record["case_label"],
                "instance": record["instance"], "method": record["method"], "method_id": method_id,
                "solver_sha256": solver_hash, "input_sha256": sha256(input_path),
                "flags": flags, "threads": threads, "timelimit_s": 900.0,
                "watchdog_s": 945.0, "reused": False}
    cached = load_cache(key, metadata)
    if cached:
        return cached, metadata
    with tempfile.TemporaryDirectory(prefix="jcc_batch3b_") as temp:
        out = Path(temp) / "result.json"
        command = [str(EXE), "--input", str(input_path), "--method", cli_method(method_id),
                   "--threads", str(threads), "--timelimit", "900", *flags, "--json-out", str(out)]
        started = time.perf_counter()
        try:
            process = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, timeout=945)
            result = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
            if process.returncode != 0 or not result:
                result["status"] = "PROCESS_ERROR"
                result["error"] = (process.stderr or process.stdout or "missing solver JSON")[-3000:]
            result.setdefault("total_time_s", time.perf_counter() - started)
            stdout, stderr = process.stdout[-4000:], process.stderr[-4000:]
        except subprocess.TimeoutExpired as error:
            result = {"status": "EXTERNAL_TIMEOUT", "has_incumbent": False,
                      "total_time_s": time.perf_counter() - started,
                      "error": "external watchdog 945s expired"}
            stdout, stderr = str(error.stdout or "")[-4000:], str(error.stderr or "")[-4000:]
    payload = {"_batch3b": metadata, "solver_result": result, "stdout_tail": stdout, "stderr_tail": stderr}
    atomic_json(cache_path(key), payload)
    return payload, metadata


def run_record(record: dict, cache_key: str, method_id: str, solver_hash: str,
               reuse_suite: str | None = None, reuse_method: str | None = None,
               reuse_key: str | None = None) -> dict:
    if reuse_key:
        source_path = cache_path(reuse_key)
        old = json.loads(source_path.read_text(encoding="utf-8"))
        metadata = {"module": record["module"], "case_label": record["case_label"],
                    "instance": record["instance"], "method": record["method"], "method_id": method_id,
                    "solver_sha256": solver_hash, "input_sha256": sha256(record["input_path"]),
                    "threads": record.get("threads", 4), "timelimit_s": 900.0,
                    "reused": True, "source_json": str(source_path)}
        payload = {"_batch3b": metadata, "solver_result": old["solver_result"],
                   "reused_from": str(source_path)}
        atomic_json(cache_path(cache_key), payload)
    elif reuse_suite:
        payload, metadata = reuse_old(record, cache_key, reuse_method or method_id, reuse_suite, solver_hash)
    else:
        payload, metadata = execute_new(record, cache_key, method_id, solver_hash)
    return row_from(record, payload, metadata)


def write_rows(path: Path, rows: list[dict]) -> None:
    atomic_csv(path, rows)


def from_history(case_name: str, suite: str, input_path: Path, module: str, label: str,
                 method: str, method_id: str, threads: int = 4, **extra) -> dict:
    n_nodes, n_arcs, n_commodities, n_scenarios = dimensions(input_path)
    return {"module": module, "study": extra.get("study", ""), "level": extra.get("level", ""),
            "case_label": label, "instance": case_name, "network": extra.get("network", ""),
            "source_suite": suite, "input_path": input_path,
            "n_nodes": n_nodes, "n_arcs": n_arcs, "n_commodities": n_commodities,
            "n_scenarios": n_scenarios, "alpha": extra.get("alpha", 0.1),
            "rho": extra.get("rho", 0.5), "method": method, "method_id": method_id,
            "threads": threads, "flags": extra.get("flags", [])}


def run_module1(solver_hash: str) -> list[dict]:
    cases = [
        ("batch1_canadr", "r04_9_S1000.jcc", DATA_BATCH1),
        ("batch1_canadr", "r06_9_S512.jcc", DATA_BATCH1),
        ("batch1_canadr", "r07_7_S512.jcc", DATA_BATCH1),
        ("batch1_canadr", "r12_7_S1000.jcc", DATA_BATCH1),
        ("batch2_sndlib", "abilene_S512.jcc", DATA_BATCH2),
        ("batch2_sndlib", "nobel_us_S512.jcc", DATA_BATCH2),
        ("batch2_sndlib", "atlanta_S512.jcc", DATA_BATCH2),
        ("batch2_sndlib", "geant_S256.jcc", DATA_BATCH2),
    ]
    levels = (("L0_Wouda24", "wouda24", "wouda24", "reuse"),
              ("L1a_FlowMIS_Mix", "luedtke14_base", "luedtke14_base", "reuse"),
              ("L1b_Plus_PrefixLift", "luedtke14_base", "luedtke14_base", "l1b"),
              ("L2_Plus_MetricTrunc", "pmqm_frozen", "pmqm_frozen", "l2"),
              ("L3_Plus_CondNode", "pmqm_frozen", "pmqm_frozen", "l3"),
              ("L4_PMQM_Frozen", "pmqm_frozen", "pmqm_frozen", "reuse"),
              ("L5_Neg_RayPool", "pmqm_frozen", "pmqm_frozen", "l5"))
    rows = []
    total = len(cases) * len(levels)
    done = 0
    csv_path = RESULTS / "table5_ablation_raw.csv"
    for suite, instance, data_dir in cases:
        for level, display_method, method_id, flavor in levels:
            done += 1
            input_path = data_dir / instance
            record = from_history(instance, suite, input_path, "module1_table5", level, display_method,
                                  method_id, level=level,
                                  flags=flags_for(method_id, "l1b" if flavor == "l1b" else flavor))
            key = f"m1__{Path(instance).stem}__{level}"
            if flavor == "reuse":
                row = run_record(record, key, method_id, solver_hash,
                                 reuse_suite=suite, reuse_method=method_id)
            else:
                row = run_record(record, key, method_id, solver_hash)
                print(f"[TABLE5 {done}/{total}] {instance} {level} {row['final_status']} "
                      f"time={row.get('total_time_s')}", flush=True)
            rows.append(row)
            write_rows(csv_path, rows)
    return rows


def run_module2(solver_hash: str) -> list[dict]:
    cases = [
        ("batch1_canadr", "r06_9_S512.jcc", DATA_BATCH1),
        ("batch1_canadr", "r07_7_S512.jcc", DATA_BATCH1),
        ("batch2_sndlib", "polska_S512.jcc", DATA_BATCH2),
        ("batch2_sndlib", "nobel_us_S512.jcc", DATA_BATCH2),
        ("batch2_sndlib", "atlanta_S512.jcc", DATA_BATCH2),
        ("batch2_sndlib", "france_S256.jcc", DATA_BATCH2),
    ]
    rows = []
    csv_path = RESULTS / "table6a_scaling_pcores.csv"
    for suite, instance, data_dir in cases:
        input_path = data_dir / instance
        for threads in (1, 2, 4):
            record = from_history(instance, suite, input_path, "module2_table6a", f"{instance}_T{threads}",
                                  "pmqm_frozen", "pmqm_frozen", threads,
                                  flags=flags_for("pmqm_frozen"))
            key = f"m2__{Path(instance).stem}__T{threads}"
            if threads == 4:
                row = run_record(record, key, "pmqm_frozen", solver_hash,
                                 reuse_suite=suite, reuse_method="pmqm_frozen")
            else:
                row = run_record(record, key, "pmqm_frozen", solver_hash)
                print(f"[TABLE6A] {instance} threads={threads} {row['final_status']} "
                      f"time={row.get('total_time_s')}", flush=True)
            rows.append(row); write_rows(csv_path, rows)
    return rows


def run_module3(solver_hash: str, data_manifest: dict) -> list[dict]:
    rows = []
    csv_path = RESULTS / "fig2_scenario_scaling.csv"
    for item in data_manifest["scaling_s"]:
        suite = "batch1_canadr" if item["network"].startswith("r") else "batch2_sndlib"
        input_path = Path(item["data_path"])
        instance = item["instance"]
        for method_id in METHOD_IDS:
            record = from_history(instance, suite, input_path, "module3_figure2", item["network"],
                                  method_id, method_id, 4, network=item["network"],
                                  alpha=0.1, rho=0.5, study="scenario_scaling", flags=flags_for(method_id))
            key = f"m3__{Path(instance).stem}__{method_id}"
            if item["reused"]:
                row = run_record(record, key, method_id, solver_hash,
                                 reuse_suite=suite, reuse_method=method_id)
            else:
                row = run_record(record, key, method_id, solver_hash)
                print(f"[FIG2] {instance} {method_id} {row['final_status']} "
                      f"time={row.get('total_time_s')}", flush=True)
            rows.append(row); write_rows(csv_path, rows)
    return rows


def run_module4(solver_hash: str, data_manifest: dict) -> list[dict]:
    rows = []
    csv_path = RESULTS / "table6b_sensitivity_raw.csv"
    # 4A: 3 real SNDlib networks x 5 alpha x 3 rho; the base cell reuses Batch 2.
    sensitivity_items = [item for item in data_manifest["sensitivity"] if item["network"] in ("polska", "abilene", "nobel-us")]
    pareto_results = {}
    for item in sensitivity_items:
        input_path = Path(item["data_path"])
        instance = item["instance"]
        method_id = "pmqm_frozen"
        record = from_history(instance, "batch2_sndlib", input_path, "module4_sensitivity", item["network"],
                              "pmqm_frozen", method_id, 4, network=item["network"],
                              alpha=item["alpha"], rho=item["rho"], study="4A_pareto",
                              flags=flags_for("pmqm_frozen"))
        key = f"m4a__{item['network']}__a{int(round(item['alpha']*100)):03d}__r{int(round(item['rho']*100)):03d}"
        if item.get("reused_batch2"):
            row = run_record(record, key, method_id, solver_hash,
                             reuse_suite="batch2_sndlib", reuse_method="pmqm_frozen")
        else:
            row = run_record(record, key, method_id, solver_hash)
            print(f"[TABLE6B 4A] {item['network']} alpha={item['alpha']} rho={item['rho']} "
                  f"{row['final_status']} time={row.get('total_time_s')}", flush=True)
        rows.append(row); pareto_results[(item["network"], item["alpha"], item["rho"])] = (row, key)
        write_rows(csv_path, rows)

    extremes = ((0.05, 0.5), (0.20, 0.5), (0.10, 0.0), (0.10, 0.8))
    # Add four r07 robustness points; PMQM runs here are new because 4A only covers SNDlib.
    r07_items = [item for item in data_manifest["sensitivity"] if item["network"] == "r07"]
    for item in r07_items:
        for method_id in METHOD_IDS:
            input_path = Path(item["data_path"])
            record = from_history(item["instance"], "batch1_canadr", input_path, "module4_sensitivity",
                                  "r07_7_S256", method_id, method_id, 4, network="r07",
                                  alpha=item["alpha"], rho=item["rho"], study="4B_robustness",
                                  flags=flags_for(method_id))
            key = f"m4b__r07__a{int(round(item['alpha']*100)):03d}__r{int(round(item['rho']*100)):03d}__{method_id}"
            row = run_record(record, key, method_id, solver_hash)
            rows.append(row); write_rows(csv_path, rows)
            print(f"[TABLE6B 4B] r07 alpha={item['alpha']} rho={item['rho']} {method_id} "
                  f"{row['final_status']} time={row.get('total_time_s')}", flush=True)
    # Add 4B Wouda/FlowMIS rows for Polska and Abilene; PMQM is reused from 4A.
    for network in ("polska", "abilene"):
        for alpha, rho in extremes:
            item = next(item for item in sensitivity_items if item["network"] == network and
                        abs(item["alpha"] - alpha) < 1e-9 and abs(item["rho"] - rho) < 1e-9)
            input_path = Path(item["data_path"])
            for method_id in ("wouda24", "luedtke14_base"):
                record = from_history(item["instance"], "batch2_sndlib", input_path, "module4_sensitivity",
                                      item["instance"], method_id, method_id, 4, network=network,
                                      alpha=alpha, rho=rho, study="4B_robustness",
                                      flags=flags_for(method_id))
                key = f"m4b__{network}__a{int(round(alpha*100)):03d}__r{int(round(rho*100)):03d}__{method_id}"
                row = run_record(record, key, method_id, solver_hash)
                rows.append(row); write_rows(csv_path, rows)
                print(f"[TABLE6B 4B] {network} alpha={alpha} rho={rho} {method_id} "
                      f"{row['final_status']} time={row.get('total_time_s')}", flush=True)
            pareto_row, pareto_key = pareto_results[(network, alpha, rho)]
            pmqm_record = from_history(item["instance"], "batch2_sndlib", input_path, "module4_sensitivity",
                                       item["instance"], "pmqm_frozen", "pmqm_frozen", 4,
                                       network=network, alpha=alpha, rho=rho, study="4B_robustness",
                                       flags=flags_for("pmqm_frozen"))
            key = f"m4b__{network}__a{int(round(alpha*100)):03d}__r{int(round(rho*100)):03d}__pmqm_frozen"
            row = run_record(pmqm_record, key, "pmqm_frozen", solver_hash, reuse_key=pareto_key)
            rows.append(row); write_rows(csv_path, rows)
    return rows


def main() -> None:
    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    if not audit.get("ABILENE_DECOMP_VERIFIED_TRUE"):
        raise RuntimeError("Step 0 HiGHS truth audit failed; modules are blocked")
    data_manifest = json.loads(DATA_MANIFEST.read_text(encoding="utf-8"))
    solver_hash = sha256(EXE)
    if solver_hash.lower() != str(data_manifest["solver_sha256"]).lower():
        raise RuntimeError("Release solver changed after input manifest creation")
    RUNS.mkdir(parents=True, exist_ok=True)
    print("Starting Module 1 Table 5", flush=True)
    run_module1(solver_hash)
    print("Starting Module 2 Table 6A", flush=True)
    run_module2(solver_hash)
    print("Starting Module 3 Figure 2 scaling", flush=True)
    run_module3(solver_hash, data_manifest)
    print("Starting Module 4 sensitivity/robustness", flush=True)
    run_module4(solver_hash, data_manifest)
    print("Batch3B solver modules complete", flush=True)


if __name__ == "__main__":
    main()
