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
DATA = PROJECT / "data_jcc_batch3_dense"
RESULTS = PROJECT / "results_batch3a"
RUNS = RESULTS / "runs_dense"
MANIFEST_PATH = RESULTS / "batch3a_manifest.json"
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
EXPECTED_SOLVER_SHA256 = "f4231cbc50a5c45bf9e65b91ca5cfe769f2642ad72f528b9326cc0687e08eb98"
LIMIT = 900.0
THREADS = 4
METHODS = ("wouda24", "luedtke14_base", "pmqm_frozen", "def_benders")
CSV_COLUMNS = (
    "case_label", "instance", "source_file", "n_nodes", "n_arcs", "n_commodities", "n_scenarios",
    "method", "root_lp_base", "root_lp_final", "root_warm_s", "bc_time_s", "total_time_s",
    "bc_nodes", "flowmis_lp_calls", "avg_flowmis_lp_ms", "mqm_q_cuts", "mqm_mix_cuts",
    "final_status", "final_best_bound", "final_incumbent", "final_gap_pct", "open_arcs_ratio", "error",
)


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
    if method == "def_benders":
        return "def_benders", common
    raise ValueError(method)


def cache_path(case: dict, method: str) -> Path:
    return RUNS / f"{Path(case['instance']).stem}__{method}.json"


def run_spec(case: dict, method: str, solver_hash: str) -> dict:
    path = DATA / case["instance"]
    cli_method, flags = arm_spec(method)
    return {"case_label": case["case_label"], "instance": case["instance"],
            "source_sha256": case["source_sha256"], "input_sha256": sha256(path),
            "solver_sha256": solver_hash, "method": method, "cli_method": cli_method,
            "flags": flags, "timelimit_s": LIMIT, "threads": THREADS,
            "watchdog_s": 990.0 if method == "def_benders" else 945.0}


def load_cache(case: dict, method: str, solver_hash: str) -> dict | None:
    path = cache_path(case, method)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("_batch3a_dense") != run_spec(case, method, solver_hash):
            print(f"Ignoring non-matching dense cache {path.name}", flush=True)
            return None
        if isinstance(value.get("solver_result"), dict) and isinstance(value["solver_result"].get("status"), str):
            return value
    except (OSError, ValueError, TypeError):
        return None
    return None


def row_for(case: dict, method: str, payload: dict | None) -> dict:
    result = payload["solver_result"] if payload else {"status": "NOT_RUN"}
    has_incumbent = bool(result.get("has_incumbent", False))
    return {
        "case_label": case["case_label"], "instance": case["instance"],
        "source_file": case["source_file"], "n_nodes": case["n_nodes"], "n_arcs": case["n_arcs"],
        "n_commodities": case["n_commodities"], "n_scenarios": case["n_scenarios"],
        "method": method, "root_lp_base": result.get("root_lp_base"),
        "root_lp_final": result.get("root_lp_final"), "root_warm_s": result.get("root_warm_s"),
        "bc_time_s": result.get("bc_time_s"), "total_time_s": result.get("total_time_s"),
        "bc_nodes": result.get("bc_nodes"), "flowmis_lp_calls": result.get("flowmis_lp_calls"),
        "avg_flowmis_lp_ms": result.get("avg_flowmis_lp_ms"),
        "mqm_q_cuts": result.get("mqm_q_cuts"), "mqm_mix_cuts": result.get("mqm_mix_cuts"),
        "final_status": result.get("status", "NOT_RUN"), "final_best_bound": result.get("best_bound"),
        "final_incumbent": result.get("incumbent") if has_incumbent else None,
        "final_gap_pct": result.get("gap_pct") if has_incumbent else None,
        "open_arcs_ratio": result.get("open_arcs_ratio") if has_incumbent else None,
        "error": result.get("error", ""),
    }


def all_rows(cases: list[dict], solver_hash: str) -> list[dict]:
    return [row_for(case, method, load_cache(case, method, solver_hash))
            for case in cases for method in METHODS]


def run_one(case: dict, method: str, solver_hash: str) -> dict:
    cached = load_cache(case, method, solver_hash)
    if cached:
        return cached
    expected = run_spec(case, method, solver_hash)
    path = DATA / case["instance"]
    n_nodes, n_arcs, n_commodities, n_scenarios = dimensions(path)
    product = n_arcs * n_commodities * n_scenarios
    cli_method, flags = arm_spec(method)
    if method == "def_benders" and product > 1_500_000:
        result = {"instance": case["instance"], "method": cli_method,
                  "status": "SKIPPED_DEF_SIZE_CAP", "has_incumbent": False,
                  "total_time_s": 0.0,
                  "error": f"n_arcs*n_commodities*n_scenarios={product} exceeds 1500000"}
        payload = {"_batch3a_dense": expected, "solver_result": result,
                   "stdout_tail": "", "stderr_tail": ""}
        atomic_json(cache_path(case, method), payload)
        print(f"[TABLE4] skip DEF_Benders {case['instance']} product={product}", flush=True)
        return payload
    with tempfile.TemporaryDirectory(prefix="jcc_batch3a_dense_") as temp:
        json_out = Path(temp) / "result.json"
        command = [str(EXE), "--input", str(path), "--method", cli_method,
                   *flags, "--json-out", str(json_out)]
        started = time.perf_counter()
        watchdog = expected["watchdog_s"]
        try:
            process = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, timeout=watchdog)
            result = json.loads(json_out.read_text(encoding="utf-8")) if json_out.is_file() else {}
            if process.returncode != 0 or not result:
                result["status"] = "PROCESS_ERROR"
                result["error"] = (process.stderr or process.stdout or "missing solver JSON")[-4000:]
            result.setdefault("total_time_s", time.perf_counter() - started)
            stdout, stderr = process.stdout[-6000:], process.stderr[-6000:]
        except subprocess.TimeoutExpired as error:
            result = {"status": "EXTERNAL_TIMEOUT", "has_incumbent": False,
                      "total_time_s": time.perf_counter() - started,
                      "error": f"watchdog {watchdog:.1f}s expired"}
            stdout, stderr = str(error.stdout or "")[-6000:], str(error.stderr or "")[-6000:]
    payload = {"_batch3a_dense": expected, "solver_result": result,
               "stdout_tail": stdout, "stderr_tail": stderr}
    atomic_json(cache_path(case, method), payload)
    return payload


def main() -> None:
    if not EXE.is_file() or sha256(EXE).lower() != EXPECTED_SOLVER_SHA256:
        raise RuntimeError("Release solver hash differs from the regression-gated binary")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cases = manifest.get("dense_cases", [])
    if len(cases) != 8:
        raise RuntimeError(f"Expected eight dense cases in manifest; found {len(cases)}")
    for case in cases:
        found = dimensions(DATA / case["instance"])
        expected = (case["n_nodes"], case["n_arcs"], case["n_commodities"], case["n_scenarios"])
        if found != expected:
            raise RuntimeError(f"Dense header mismatch for {case['instance']}")
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    solver_hash = sha256(EXE)
    rows = all_rows(cases, solver_hash)
    atomic_csv(RESULTS / "table4_dense_raw.csv", rows)
    started = time.perf_counter()
    total = len(cases) * len(METHODS)
    done = 0
    for case in cases:
        for method in METHODS:
            done += 1
            payload = load_cache(case, method, solver_hash)
            if payload is None:
                product = case["n_arcs"] * case["n_commodities"] * case["n_scenarios"]
                print(f"[{done}/{total}] launch {case['case_label']} {method} A*K*S={product}", flush=True)
                payload = run_one(case, method, solver_hash)
            row = row_for(case, method, payload)
            rows = all_rows(cases, solver_hash)
            atomic_csv(RESULTS / "table4_dense_raw.csv", rows)
            print(f"[{done}/{total}] {case['case_label']} {method} {row['final_status']} "
                  f"time={row.get('total_time_s')} gap={row.get('final_gap_pct')} "
                  f"elapsed={(time.perf_counter()-started)/60:.1f}min", flush=True)
    print(f"TABLE4 DENSE COMPLETE: {total} rows", flush=True)


if __name__ == "__main__":
    main()
