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
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
RESULTS = PROJECT / "results_batch3a"
RUNS = RESULTS / "runs_autobenders"
MANIFEST_PATH = RESULTS / "batch3a_manifest.json"
BATCH1_CSV = PROJECT / "results_batch1_canadr" / "batch1_raw_results.csv"
BATCH2_CSV = PROJECT / "results_batch2_sndlib" / "batch2_raw_results.csv"
REGRESSION_PATH = RESULTS / "batch3a_regression_audit.json"
EXPECTED_SOLVER_SHA256 = "f4231cbc50a5c45bf9e65b91ca5cfe769f2642ad72f528b9326cc0687e08eb98"
LIMIT = 900.0
THREADS = 4
CSV_COLUMNS = (
    "suite", "instance", "n_nodes", "n_arcs", "n_commodities", "n_scenarios",
    "method", "root_lp_base", "root_lp_final", "root_warm_s", "bc_time_s", "total_time_s",
    "bc_nodes", "flowmis_lp_calls", "avg_flowmis_lp_ms", "mqm_q_cuts", "mqm_mix_cuts",
    "final_status", "final_best_bound", "final_incumbent", "final_gap_pct", "open_arcs_ratio",
    "pmqm_incumbent", "objective_relative_difference", "consistency_pass", "error",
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
            writer.writerow({field: row.get(field, "") for field in CSV_COLUMNS})
    os.replace(temporary, path)


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def dims(path: Path) -> tuple[int, int, int, int]:
    fields = path.read_text(encoding="ascii").splitlines()[0].split()
    if len(fields) != 8 or fields[0] != "JCC_V1":
        raise ValueError(f"Malformed JCC header: {path}")
    return tuple(map(int, fields[2:6]))


def build_cases() -> list[dict]:
    cases = []
    for suite, csv_path, data_dir in (
        ("batch1_canadr", BATCH1_CSV, PROJECT / "data_jcc_batch1"),
        ("batch2_sndlib", BATCH2_CSV, PROJECT / "data_jcc_batch2_sndlib"),
    ):
        rows = read_csv(csv_path)
        def_rows = [row for row in rows if row.get("method") == "def" and
                    row.get("final_status") != "SKIPPED_DEF_SIZE_CAP"]
        pmqm = {row["instance"]: row for row in rows if row.get("method") == "pmqm_frozen"}
        for def_row in def_rows:
            name = def_row["instance"]
            reference = pmqm.get(name)
            if reference is None or "integer optimal" not in str(reference.get("final_status", "")).lower():
                raise RuntimeError(f"Missing proven PMQM reference for {suite}:{name}")
            path = data_dir / name
            n_nodes, n_arcs, n_commodities, n_scenarios = dims(path)
            cases.append({
                "suite": suite, "instance": name, "path": path,
                "input_sha256": sha256(path), "n_nodes": n_nodes, "n_arcs": n_arcs,
                "n_commodities": n_commodities, "n_scenarios": n_scenarios,
                "pmqm_incumbent": float(reference["final_incumbent"]),
                "pmqm_status": reference["final_status"],
            })
    if sum(item["suite"] == "batch1_canadr" for item in cases) != 29:
        raise RuntimeError("Expected exactly 29 Batch 1 DEF-eligible cases")
    if sum(item["suite"] == "batch2_sndlib" for item in cases) != 9:
        raise RuntimeError("Expected exactly 9 Batch 2 DEF-eligible cases including polska_S10")
    if len(cases) != 38:
        raise RuntimeError(f"Expected 38 Auto-Benders arms, found {len(cases)}")
    return cases


def run_spec(case: dict, solver_hash: str) -> dict:
    return {"suite": case["suite"], "instance": case["instance"],
            "input_sha256": case["input_sha256"], "solver_sha256": solver_hash,
            "method": "def_benders", "threads": THREADS, "timelimit_s": LIMIT,
            "watchdog_s": 990.0, "pmqm_incumbent": case["pmqm_incumbent"]}


def cache_path(case: dict) -> Path:
    stem = Path(case["instance"]).stem
    return RUNS / f"{case['suite']}__{stem}__def_benders.json"


def load_cache(case: dict, solver_hash: str) -> dict | None:
    path = cache_path(case)
    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        if value.get("_batch3a") != run_spec(case, solver_hash):
            print(f"Ignoring non-matching cache {path.name}", flush=True)
            return None
        if not isinstance(value.get("solver_result"), dict) or not isinstance(value["solver_result"].get("status"), str):
            return None
        return value
    except (OSError, ValueError, TypeError):
        return None


def row_for(case: dict, payload: dict | None) -> dict:
    result = payload["solver_result"] if payload else {"status": "NOT_RUN"}
    has_incumbent = bool(result.get("has_incumbent", False))
    incumbent = result.get("incumbent") if has_incumbent else None
    rel_diff = None
    consistency = None
    if incumbent is not None and "integer optimal" in str(result.get("status", "")).lower():
        rel_diff = abs(float(incumbent) - case["pmqm_incumbent"]) / max(1.0, abs(case["pmqm_incumbent"]))
        consistency = rel_diff <= 1e-3
    return {
        "suite": case["suite"], "instance": case["instance"], "n_nodes": case["n_nodes"],
        "n_arcs": case["n_arcs"], "n_commodities": case["n_commodities"],
        "n_scenarios": case["n_scenarios"], "method": "def_benders",
        "root_lp_base": result.get("root_lp_base"), "root_lp_final": result.get("root_lp_final"),
        "root_warm_s": result.get("root_warm_s"), "bc_time_s": result.get("bc_time_s"),
        "total_time_s": result.get("total_time_s"), "bc_nodes": result.get("bc_nodes"),
        "flowmis_lp_calls": result.get("flowmis_lp_calls"),
        "avg_flowmis_lp_ms": result.get("avg_flowmis_lp_ms"),
        "mqm_q_cuts": result.get("mqm_q_cuts"), "mqm_mix_cuts": result.get("mqm_mix_cuts"),
        "final_status": result.get("status", "NOT_RUN"), "final_best_bound": result.get("best_bound"),
        "final_incumbent": incumbent if has_incumbent else None,
        "final_gap_pct": result.get("gap_pct") if has_incumbent else None,
        "open_arcs_ratio": result.get("open_arcs_ratio") if has_incumbent else None,
        "pmqm_incumbent": case["pmqm_incumbent"],
        "objective_relative_difference": rel_diff, "consistency_pass": consistency,
        "error": result.get("error", ""),
    }


def run_one(case: dict, solver_hash: str) -> dict:
    cached = load_cache(case, solver_hash)
    if cached:
        return cached
    expected = run_spec(case, solver_hash)
    with tempfile.TemporaryDirectory(prefix="jcc_batch3a_benders_") as temp:
        json_out = Path(temp) / "result.json"
        command = [str(EXE), "--input", str(case["path"]), "--method", "def_benders",
                   "--threads", str(THREADS), "--timelimit", str(LIMIT), "--forcing", "none",
                   "--json-out", str(json_out)]
        started = time.perf_counter()
        try:
            process = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True,
                                     timeout=expected["watchdog_s"])
            result = json.loads(json_out.read_text(encoding="utf-8")) if json_out.is_file() else {}
            if process.returncode != 0 or not result:
                result["status"] = "PROCESS_ERROR"
                result["error"] = (process.stderr or process.stdout or "missing solver JSON")[-4000:]
            result.setdefault("total_time_s", time.perf_counter() - started)
            stdout, stderr = process.stdout[-6000:], process.stderr[-6000:]
        except subprocess.TimeoutExpired as error:
            result = {"status": "EXTERNAL_TIMEOUT", "has_incumbent": False,
                      "total_time_s": time.perf_counter() - started,
                      "error": f"external watchdog {expected['watchdog_s']:.1f}s expired"}
            stdout, stderr = str(error.stdout or "")[-6000:], str(error.stderr or "")[-6000:]
    payload = {"_batch3a": expected, "solver_result": result,
               "stdout_tail": stdout, "stderr_tail": stderr}
    atomic_json(cache_path(case), payload)
    return payload


def update_manifest(cases: list[dict], solver_hash: str) -> None:
    regression = json.loads(REGRESSION_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8")) if MANIFEST_PATH.is_file() else {}
    manifest["solver_sha256"] = solver_hash
    manifest["regression_audit"] = regression
    manifest["autobenders_cases"] = [
        {"suite": case["suite"], "instance": case["instance"],
         "input_sha256": case["input_sha256"], "n_nodes": case["n_nodes"],
         "n_arcs": case["n_arcs"], "n_commodities": case["n_commodities"],
         "n_scenarios": case["n_scenarios"], "pmqm_incumbent": case["pmqm_incumbent"]}
        for case in cases]
    atomic_json(MANIFEST_PATH, manifest)


def main() -> None:
    if not EXE.is_file() or sha256(EXE).lower() != EXPECTED_SOLVER_SHA256:
        raise RuntimeError("Release solver hash differs from the 4/4 regression-gated binary")
    regression = json.loads(REGRESSION_PATH.read_text(encoding="utf-8"))
    if not regression.get("all_passed"):
        raise RuntimeError("Regression audit is not fully passing")
    cases = build_cases()
    RESULTS.mkdir(parents=True, exist_ok=True)
    RUNS.mkdir(parents=True, exist_ok=True)
    solver_hash = sha256(EXE)
    update_manifest(cases, solver_hash)
    rows = [row_for(case, load_cache(case, solver_hash)) for case in cases]
    atomic_csv(RESULTS / "batch3a_autobenders_raw.csv", rows)
    start = time.perf_counter()
    for index, case in enumerate(cases, 1):
        payload = load_cache(case, solver_hash)
        if payload is None:
            print(f"[{index}/38] launch {case['suite']} {case['instance']} "
                  f"A*K*S={case['n_arcs'] * case['n_commodities'] * case['n_scenarios']}", flush=True)
            payload = run_one(case, solver_hash)
        row = row_for(case, payload)
        rows = [row_for(item, load_cache(item, solver_hash)) for item in cases]
        atomic_csv(RESULTS / "batch3a_autobenders_raw.csv", rows)
        print(f"[{index}/38] {case['suite']} {case['instance']} {row['final_status']} "
              f"time={row.get('total_time_s')} gap={row.get('final_gap_pct')} "
              f"consistency={row['consistency_pass']} elapsed={(time.perf_counter()-start)/60:.1f}min", flush=True)
    print("AUTO-BENDERS PART A COMPLETE: 38/38 arms", flush=True)


if __name__ == "__main__":
    main()
