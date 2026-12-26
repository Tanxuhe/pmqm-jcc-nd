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

PROJECT = Path(__file__).resolve().parents[2]
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
RESULTS = PROJECT / "results_batch3a"
REGRESSION = RESULTS / "regression"
LIMIT = 900.0
THREADS = 4
CASES = (
    ("r04_7_S32", "data_jcc/r04_7_S32.jcc", "def_benders", "def_benders", 7744.0),
    ("polska_S10", "data_jcc_batch2_sndlib/polska_S10.jcc", "def_benders", "def_benders", 8782.0),
    ("r04_7_S32", "data_jcc/r04_7_S32.jcc", "pmqm_frozen", "par_mqm_full", 7744.0),
    ("r05_7_S128", "data_jcc/r05_7_S128.jcc", "pmqm_frozen", "par_mqm_full", 16924.0),
)
PMQM_FLAGS = ["--forcing", "none", "--relax-depth", "-1", "--conditional-mean", "1",
              "--root-mqm-warmup", "1", "--ray-pool", "0", "--truncation", "1",
              "--node-cuts", "1", "--prefix-lifting", "1"]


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


def run_one(case: tuple, solver_hash: str) -> dict:
    label, relative_input, method, cli_method, expected_obj = case
    input_path = PROJECT / relative_input
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    key = f"{label}__{method}"
    output_path = REGRESSION / f"{key}.json"
    metadata = {"input": relative_input, "input_sha256": sha256(input_path),
                "method": method, "cli_method": cli_method, "expected_objective": expected_obj,
                "solver_sha256": solver_hash, "threads": THREADS, "timelimit_s": LIMIT}
    if output_path.is_file():
        old = json.loads(output_path.read_text(encoding="utf-8"))
        if old.get("_regression") == metadata and isinstance(old.get("solver_result"), dict):
            return old

    flags = PMQM_FLAGS if method == "pmqm_frozen" else ["--forcing", "none"]
    watchdog = 945.0 if method == "pmqm_frozen" else 990.0
    with tempfile.TemporaryDirectory(prefix="jcc_batch3a_regression_") as temp:
        out_json = Path(temp) / "result.json"
        command = [str(EXE), "--input", str(input_path), "--method", cli_method,
                   "--threads", str(THREADS), "--timelimit", str(LIMIT),
                   *flags, "--json-out", str(out_json)]
        started = time.perf_counter()
        try:
            process = subprocess.run(command, cwd=PROJECT, capture_output=True, text=True, timeout=watchdog)
            result = json.loads(out_json.read_text(encoding="utf-8")) if out_json.is_file() else {}
            if process.returncode != 0 or not result:
                result["status"] = "PROCESS_ERROR"
                result["error"] = (process.stderr or process.stdout or "missing solver JSON")[-4000:]
            result.setdefault("total_time_s", time.perf_counter() - started)
            stdout_tail, stderr_tail = process.stdout[-6000:], process.stderr[-6000:]
        except subprocess.TimeoutExpired as error:
            result = {"status": "EXTERNAL_TIMEOUT", "has_incumbent": False,
                      "total_time_s": time.perf_counter() - started,
                      "error": f"watchdog {watchdog:.1f}s expired"}
            stdout_tail, stderr_tail = str(error.stdout or "")[-6000:], str(error.stderr or "")[-6000:]
    incumbent = result.get("incumbent") if result.get("has_incumbent") else None
    optimal = "integer optimal" in str(result.get("status", "")).lower()
    absolute_error = abs(float(incumbent) - expected_obj) if incumbent is not None else None
    passed = optimal and absolute_error is not None and absolute_error <= 1e-3
    wrapper = {"_regression": metadata, "solver_result": result,
               "expected_objective": expected_obj, "absolute_objective_error": absolute_error,
               "passed": passed, "stdout_tail": stdout_tail, "stderr_tail": stderr_tail}
    atomic_json(output_path, wrapper)
    print(f"[REGRESSION] {key} {result.get('status')} objective={incumbent} "
          f"expected={expected_obj} pass={passed} time={result.get('total_time_s')}", flush=True)
    return wrapper


def main() -> None:
    if not EXE.is_file():
        raise FileNotFoundError(EXE)
    solver_hash = sha256(EXE)
    REGRESSION.mkdir(parents=True, exist_ok=True)
    results = [run_one(case, solver_hash) for case in CASES]
    audit = {"solver_sha256": solver_hash, "all_passed": all(item["passed"] for item in results),
             "checks": [{"input": item["_regression"]["input"], "method": item["_regression"]["method"],
                         "status": item["solver_result"].get("status"),
                         "expected": item["expected_objective"],
                         "incumbent": item["solver_result"].get("incumbent")
                         if item["solver_result"].get("has_incumbent") else None,
                         "absolute_error": item["absolute_objective_error"], "passed": item["passed"]}
                        for item in results]}
    atomic_json(RESULTS / "batch3a_regression_audit.json", audit)
    print(f"REGRESSION GATE: {sum(bool(item['passed']) for item in results)}/4 passed; "
          f"solver_sha256={solver_hash}", flush=True)
    if not audit["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
