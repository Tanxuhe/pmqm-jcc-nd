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
import os
import subprocess
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data_jcc_batch2_sndlib"
RESULTS = PROJECT / "results_batch2_sndlib"
RUNS = RESULTS / "runs"
MANIFEST = RESULTS / "batch2_manifest.json"
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
EXPECTED_SOLVER_SHA256 = "42d96d837538bad6ecc03f4b635b32fd58548a63ff6a3d40916d180867ba4b58"
LIMIT = 900.0
THREADS = 4
FORMAL_METHODS = ("wouda24", "luedtke14_base", "pmqm_frozen", "def")
GATE_METHODS = ("def", "wouda24", "luedtke14_base", "pmqm_frozen")
CSV_COLUMNS = (
    "network", "instance", "n_nodes", "n_arcs", "n_commodities", "n_scenarios", "method",
    "root_lp_base", "root_lp_final", "root_warm_s", "bc_time_s", "total_time_s", "bc_nodes",
    "flowmis_lp_calls", "avg_flowmis_lp_ms", "mqm_q_cuts", "mqm_mix_cuts", "final_status",
    "final_best_bound", "final_incumbent", "final_gap_pct", "open_arcs_ratio", "error",
)


def sha256_file(path: Path) -> str:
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


def atomic_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in CSV_COLUMNS})
    os.replace(temporary, path)


def dimensions(path: Path) -> tuple[int, int, int, int]:
    fields = path.read_text(encoding="ascii").splitlines()[0].split()
    if len(fields) != 8 or fields[0] != "JCC_V1":
        raise ValueError(f"Malformed JCC header: {path}")
    return tuple(map(int, fields[2:6]))


def arm_spec(method: str) -> tuple[str, list[str]]:
    common = ["--forcing", "none", "--threads", str(THREADS), "--timelimit", str(LIMIT)]
    if method == "wouda24":
        return "wouda24", common + ["--conditional-mean", "0", "--root-mqm-warmup", "0",
                                     "--relax-depth", "-1", "--ray-pool", "0", "--truncation", "0",
                                     "--node-cuts", "0", "--prefix-lifting", "1"]
    if method == "luedtke14_base":
        return "luedtke_raw", common + ["--conditional-mean", "0", "--root-mqm-warmup", "0",
                                         "--relax-depth", "-1", "--ray-pool", "0", "--truncation", "0",
                                         "--node-cuts", "0", "--prefix-lifting", "0"]
    if method == "pmqm_frozen":
        return "par_mqm_full", common + ["--conditional-mean", "1", "--root-mqm-warmup", "1",
                                          "--relax-depth", "-1", "--ray-pool", "0", "--truncation", "1",
                                          "--node-cuts", "1", "--prefix-lifting", "1"]
    if method == "def":
        return "def", common
    raise ValueError(method)


def run_spec(instance: dict, method: str, solver_hash: str) -> dict:
    path = DATA / instance["instance"]
    cli_method, flags = arm_spec(method)
    return {
        "instance": instance["instance"], "input_sha256": sha256_file(path),
        "source_sha256": instance["source_sha256"], "solver_sha256": solver_hash,
        "method": method, "cli_method": cli_method, "flags": flags,
        "timelimit_s": LIMIT, "threads": THREADS,
        "watchdog_s": 990.0 if method == "def" else 945.0,
    }


def cache_path(instance: str, method: str) -> Path:
    return RUNS / f"{Path(instance).stem}__{method}.json"


def load_cache(instance: dict, method: str, solver_hash: str) -> dict | None:
    path = cache_path(instance["instance"], method)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("_batch2") != run_spec(instance, method, solver_hash):
            print(f"Ignoring non-matching checkpoint {path.name}", flush=True)
            return None
        result = payload.get("solver_result")
        return payload if isinstance(result, dict) and isinstance(result.get("status"), str) else None
    except (OSError, ValueError, TypeError):
        print(f"Ignoring invalid checkpoint {path.name}", flush=True)
        return None


def result_row(instance: dict, method: str, result: dict) -> dict:
    has_incumbent = bool(result.get("has_incumbent", False))
    return {
        "network": instance["network"], "instance": instance["instance"],
        "n_nodes": instance["n_nodes"], "n_arcs": instance["n_arcs"],
        "n_commodities": instance["n_commodities"], "n_scenarios": instance["n_scenarios"],
        "method": method, "root_lp_base": result.get("root_lp_base"),
        "root_lp_final": result.get("root_lp_final"), "root_warm_s": result.get("root_warm_s"),
        "bc_time_s": result.get("bc_time_s"), "total_time_s": result.get("total_time_s"),
        "bc_nodes": result.get("bc_nodes"), "flowmis_lp_calls": result.get("flowmis_lp_calls"),
        "avg_flowmis_lp_ms": result.get("avg_flowmis_lp_ms"),
        "mqm_q_cuts": result.get("mqm_q_cuts"), "mqm_mix_cuts": result.get("mqm_mix_cuts"),
        "final_status": result.get("status", "NO_JSON"),
        "final_best_bound": result.get("best_bound"),
        "final_incumbent": result.get("incumbent") if has_incumbent else None,
        "final_gap_pct": result.get("gap_pct") if has_incumbent else None,
        "open_arcs_ratio": result.get("open_arcs_ratio") if has_incumbent else None,
        "error": result.get("error", ""),
    }


def all_rows(instances: list[dict], solver_hash: str) -> list[dict]:
    rows = []
    for instance in instances:
        methods = GATE_METHODS if instance["instance"] == "polska_S10.jcc" else FORMAL_METHODS
        for method in methods:
            payload = load_cache(instance, method, solver_hash)
            result = payload["solver_result"] if payload else {"status": "NOT_RUN"}
            rows.append(result_row(instance, method, result))
    return rows


def run_one(instance: dict, method: str, solver_hash: str) -> dict:
    cached = load_cache(instance, method, solver_hash)
    if cached:
        return cached
    expected = run_spec(instance, method, solver_hash)
    path = DATA / instance["instance"]
    n_nodes, n_arcs, n_commodities, n_scenarios = dimensions(path)
    product = n_arcs * n_commodities * n_scenarios
    cli_method, flags = arm_spec(method)
    if method == "def" and instance["instance"] != "polska_S10.jcc" and product > 1_500_000:
        result = {"instance": instance["instance"], "method": cli_method,
                  "status": "SKIPPED_DEF_SIZE_CAP", "has_incumbent": False, "total_time_s": 0.0,
                  "error": f"n_arcs*n_commodities*n_scenarios={product} exceeds 1500000"}
        payload = {"_batch2": expected, "solver_result": result, "stdout_tail": "", "stderr_tail": ""}
        atomic_json(cache_path(instance["instance"], method), payload)
        print(f"size-cap skip {instance['instance']} DEF product={product}", flush=True)
        return payload

    with tempfile.TemporaryDirectory(prefix="jcc_batch2_") as temp:
        json_out = Path(temp) / "solver.json"
        command = [str(EXE), "--input", str(path), "--method", cli_method,
                   *flags, "--json-out", str(json_out)]
        started = time.perf_counter()
        try:
            completed = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True,
                                       timeout=expected["watchdog_s"])
            elapsed = time.perf_counter() - started
            result = json.loads(json_out.read_text(encoding="utf-8")) if json_out.is_file() else {}
            if completed.returncode != 0:
                result["status"] = "PROCESS_ERROR"
                result["error"] = (completed.stderr or completed.stdout or
                                   f"process exit={completed.returncode}")[-4000:]
            elif not result:
                result["status"] = "PROCESS_ERROR"
                result["error"] = "Solver exited successfully without writing JSON output"
            result.setdefault("total_time_s", elapsed)
            stdout_tail, stderr_tail = completed.stdout[-8000:], completed.stderr[-8000:]
        except subprocess.TimeoutExpired as error:
            elapsed = time.perf_counter() - started
            result = {"instance": instance["instance"], "method": cli_method,
                      "status": "EXTERNAL_TIMEOUT", "has_incumbent": False, "total_time_s": elapsed,
                      "error": f"external watchdog {expected['watchdog_s']:.1f}s expired"}
            stdout_tail, stderr_tail = str(error.stdout or "")[-8000:], str(error.stderr or "")[-8000:]
    payload = {"_batch2": expected, "solver_result": result,
               "stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
    atomic_json(cache_path(instance["instance"], method), payload)
    return payload


def gate_result(instances: list[dict], solver_hash: str, csv_rows: list[dict]) -> dict:
    instance = next(item for item in instances if item["instance"] == "polska_S10.jcc")
    payloads = []
    for method in GATE_METHODS:
        cached = load_cache(instance, method, solver_hash)
        if cached is None:
            print(f"[GATE] launch polska_S10 {method}", flush=True)
            cached = run_one(instance, method, solver_hash)
        csv_rows[:] = all_rows(instances, solver_hash)
        atomic_csv(RESULTS / "batch2_raw_results.csv", csv_rows)
        row = result_row(instance, method, cached["solver_result"])
        payloads.append(row)
        print(f"[GATE] {method} {row['final_status']} time={row.get('total_time_s')} "
              f"obj={row.get('final_incumbent')} open={row.get('open_arcs_ratio')}", flush=True)
    proven = [row for row in payloads if "integer optimal" in str(row["final_status"]).lower()
              and row.get("final_incumbent") not in (None, "")]
    values = [float(row["final_incumbent"]) for row in proven]
    rel_spread = ((max(values) - min(values)) / max(1.0, max(abs(value) for value in values))
                  if len(values) == len(GATE_METHODS) else None)
    all_open_nontrivial = all(
        row.get("open_arcs_ratio") not in (None, "") and float(row["open_arcs_ratio"]) < 1.0 - 1e-9
        for row in payloads)
    passed = len(proven) == len(GATE_METHODS) and rel_spread is not None and rel_spread <= 1e-3 and all_open_nontrivial
    return {"passed": passed, "methods": GATE_METHODS, "rows": payloads,
            "max_relative_objective_spread": rel_spread,
            "all_open_arcs_ratio_below_one": all_open_nontrivial}


def main() -> None:
    if not EXE.is_file() or sha256_file(EXE).lower() != EXPECTED_SOLVER_SHA256:
        raise RuntimeError("Release solver is absent or SHA-256 differs from Batch 1")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    instances = manifest.get("instances", [])
    if len(instances) != 19:
        raise RuntimeError(f"Expected 19 JCC exports, found {len(instances)}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    for instance in instances:
        path = DATA / instance["instance"]
        found = dimensions(path)
        expected = (instance["n_nodes"], instance["n_arcs"],
                    instance["n_commodities"], instance["n_scenarios"])
        if found != expected:
            raise RuntimeError(f"Manifest/header dimensions differ for {instance['instance']}")
    solver_hash = sha256_file(EXE)
    rows = all_rows(instances, solver_hash)
    atomic_csv(RESULTS / "batch2_raw_results.csv", rows)

    total = 4 + 18 * len(FORMAL_METHODS)
    done = 0
    started_all = time.perf_counter()
    gate = gate_result(instances, solver_hash, rows)
    done = 4
    if not gate["passed"]:
        atomic_json(RESULTS / "batch2_gate_audit.json", gate)
        raise RuntimeError("polska_S10 four-arm exactness/nontriviality gate failed; formal runs stopped")
    atomic_json(RESULTS / "batch2_gate_audit.json", gate)
    print(f"[GATE] PASS max_relative_spread={gate['max_relative_objective_spread']:.3g}", flush=True)

    formal = [item for item in instances if item["instance"] != "polska_S10.jcc"]
    for instance in formal:
        for method in FORMAL_METHODS:
            done += 1
            cached = load_cache(instance, method, solver_hash)
            if cached is None:
                print(f"[{done}/{total}] launch {instance['instance']} {method} "
                      f"limit={LIMIT:.0f}s threads={THREADS}", flush=True)
                cached = run_one(instance, method, solver_hash)
            rows = all_rows(instances, solver_hash)
            atomic_csv(RESULTS / "batch2_raw_results.csv", rows)
            row = result_row(instance, method, cached["solver_result"])
            elapsed_min = (time.perf_counter() - started_all) / 60.0
            print(f"[{done}/{total}] {instance['instance']} {method} {row['final_status']} "
                  f"time={row.get('total_time_s')} gap={row.get('final_gap_pct')} "
                  f"elapsed={elapsed_min:.1f}min", flush=True)
    print(f"BATCH2 RUNS COMPLETE: {total} arms; "
          f"elapsed={(time.perf_counter() - started_all) / 3600:.2f}h", flush=True)
    print("Next: python scripts/summarize_batch2.py", flush=True)


if __name__ == "__main__":
    main()
