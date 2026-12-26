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
import sys
import tempfile
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
DATA = PROJECT / "data_jcc_batch1"
RESULTS = PROJECT / "results_batch1_canadr"
RUNS = RESULTS / "runs"
MANIFEST = RESULTS / "batch1_manifest.json"
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
LIMIT = 900.0
THREADS = 4
METHODS = ("wouda24", "luedtke14_base", "pmqm_frozen", "def")
CSV_COLUMNS = (
    "family", "topology", "instance", "n_nodes", "n_arcs", "n_commodities", "n_scenarios",
    "method", "root_lp_base", "root_lp_final", "root_warm_s", "bc_time_s", "total_time_s",
    "bc_nodes", "flowmis_lp_calls", "avg_flowmis_lp_ms", "mqm_q_cuts", "mqm_mix_cuts",
    "final_status", "final_best_bound", "final_incumbent", "final_gap_pct", "open_arcs_ratio", "error",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def atomic_write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def atomic_write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=CSV_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({column: row.get(column, "") for column in CSV_COLUMNS})
    os.replace(temporary, path)


def dimensions(path: Path) -> tuple[int, int, int, int]:
    fields = path.read_text(encoding="ascii").splitlines()[0].split()
    if len(fields) < 8 or fields[0] != "JCC_V1":
        raise ValueError(f"Malformed JCC header: {path}")
    return int(fields[2]), int(fields[3]), int(fields[4]), int(fields[5])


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
        "timelimit_s": LIMIT, "threads": THREADS, "watchdog_s": 990.0 if method == "def" else 945.0,
    }


def cache_path(instance: str, method: str) -> Path:
    return RUNS / f"{Path(instance).stem}__{method}.json"


def load_legal_cache(instance: dict, method: str, solver_hash: str) -> dict | None:
    path = cache_path(instance["instance"], method)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        expected = run_spec(instance, method, solver_hash)
        if payload.get("_batch1") != expected or not isinstance(payload.get("solver_result"), dict):
            print(f"Ignoring non-matching cache: {path.name}", flush=True)
            return None
        result = payload["solver_result"]
        if not isinstance(result.get("status"), str):
            print(f"Ignoring cache without status: {path.name}", flush=True)
            return None
        return payload
    except (OSError, ValueError, TypeError):
        print(f"Ignoring invalid cache JSON: {path.name}", flush=True)
        return None


def row_from(instance: dict, method: str, result: dict) -> dict:
    has_incumbent = bool(result.get("has_incumbent", False))
    return {
        "family": instance["family"], "topology": instance["topology"], "instance": instance["instance"],
        "n_nodes": instance["n_nodes"], "n_arcs": instance["n_arcs"],
        "n_commodities": instance["n_commodities"], "n_scenarios": instance["n_scenarios"],
        "method": method, "root_lp_base": result.get("root_lp_base"),
        "root_lp_final": result.get("root_lp_final"), "root_warm_s": result.get("root_warm_s"),
        "bc_time_s": result.get("bc_time_s"), "total_time_s": result.get("total_time_s"),
        "bc_nodes": result.get("bc_nodes"), "flowmis_lp_calls": result.get("flowmis_lp_calls"),
        "avg_flowmis_lp_ms": result.get("avg_flowmis_lp_ms"), "mqm_q_cuts": result.get("mqm_q_cuts"),
        "mqm_mix_cuts": result.get("mqm_mix_cuts"), "final_status": result.get("status", "NO_JSON"),
        "final_best_bound": result.get("best_bound"),
        "final_incumbent": result.get("incumbent") if has_incumbent else None,
        "final_gap_pct": result.get("gap_pct") if has_incumbent else None,
        "open_arcs_ratio": result.get("open_arcs_ratio") if has_incumbent else None,
        "error": result.get("error", ""),
    }


def make_rows(instances: list[dict], solver_hash: str) -> list[dict]:
    rows = []
    for instance in instances:
        for method in METHODS:
            cached = load_legal_cache(instance, method, solver_hash)
            if cached is not None:
                rows.append(row_from(instance, method, cached["solver_result"]))
            else:
                rows.append(row_from(instance, method, {"status": "NOT_RUN"}))
    return rows


def run_one(instance: dict, method: str, solver_hash: str) -> dict:
    expected = run_spec(instance, method, solver_hash)
    destination = cache_path(instance["instance"], method)
    cached = load_legal_cache(instance, method, solver_hash)
    if cached is not None:
        return cached
    path = DATA / instance["instance"]
    n_nodes, n_arcs, n_commodities, n_scenarios = dimensions(path)
    variable_product = n_arcs * n_commodities * n_scenarios
    cli_method, flags = arm_spec(method)
    if method == "def" and variable_product > 1_500_000:
        result = {
            "instance": instance["instance"], "method": cli_method,
            "status": "SKIPPED_DEF_SIZE_CAP", "has_incumbent": False,
            "total_time_s": 0.0,
            "error": f"n_arcs*n_commodities*n_scenarios={variable_product} exceeds 1500000",
        }
        wrapper = {"_batch1": expected, "solver_result": result, "stdout_tail": "", "stderr_tail": ""}
        atomic_write_json(destination, wrapper)
        print(f"DEF size-cap skip: {instance['instance']} product={variable_product}", flush=True)
        return wrapper

    with tempfile.TemporaryDirectory(prefix="jcc_batch1_") as temp:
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
            result.setdefault("total_time_s", elapsed)
            stdout_tail = completed.stdout[-8000:]
            stderr_tail = completed.stderr[-8000:]
        except subprocess.TimeoutExpired as error:
            elapsed = time.perf_counter() - started
            result = {
                "instance": instance["instance"], "method": cli_method,
                "status": "EXTERNAL_TIMEOUT", "has_incumbent": False,
                "total_time_s": elapsed,
                "error": f"external watchdog {expected['watchdog_s']:.1f}s expired; "
                         f"stdout={str(error.stdout)[-1200:]}; stderr={str(error.stderr)[-1200:]}",
            }
            stdout_tail, stderr_tail = str(error.stdout or "")[-8000:], str(error.stderr or "")[-8000:]
    wrapper = {"_batch1": expected, "solver_result": result,
               "stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
    atomic_write_json(destination, wrapper)
    return wrapper


def main() -> None:
    if not EXE.is_file():
        raise FileNotFoundError(EXE)
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"Run export first; missing {MANIFEST}")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    instances = manifest.get("instances", [])
    if len(instances) != 54:
        raise RuntimeError(f"Expected 54 manifest instances, found {len(instances)}")
    solver_hash = sha256_file(EXE)
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    total = len(instances) * len(METHODS)
    done = 0
    started_all = time.perf_counter()
    # Refresh a complete 216-line table, with NOT_RUN placeholders for arms not
    # yet completed. Each completed arm replaces one line atomically.
    atomic_write_csv(RESULTS / "batch1_raw_results.csv", make_rows(instances, solver_hash))
    for instance in instances:
        n_nodes, n_arcs, n_commodities, n_scenarios = dimensions(DATA / instance["instance"])
        expected_dim = (instance["n_nodes"], instance["n_arcs"],
                        instance["n_commodities"], instance["n_scenarios"])
        if (n_nodes, n_arcs, n_commodities, n_scenarios) != expected_dim:
            raise RuntimeError(f"Manifest/header dimension mismatch: {instance['instance']}")
        for method in METHODS:
            done += 1
            cached = load_legal_cache(instance, method, solver_hash)
            if cached is None:
                print(f"[{done}/{total}] launch {instance['instance']} {method} "
                      f"limit={LIMIT:.0f}s threads={THREADS}", flush=True)
                payload = run_one(instance, method, solver_hash)
            else:
                payload = cached
            row = row_from(instance, method, payload["solver_result"])
            atomic_write_csv(RESULTS / "batch1_raw_results.csv", make_rows(instances, solver_hash))
            elapsed_min = (time.perf_counter() - started_all) / 60.0
            print(f"[{done}/{total}] {instance['instance']} {method} "
                  f"{row['final_status']} {row.get('total_time_s')}s "
                  f"gap={row.get('final_gap_pct')} elapsed={elapsed_min:.1f}min", flush=True)
    print(f"BATCH1 RUNS COMPLETE: {total} arms; "
          f"elapsed={(time.perf_counter() - started_all) / 3600.0:.2f}h", flush=True)
    print("Next: python scripts/summarize_batch1.py", flush=True)


if __name__ == "__main__":
    main()
