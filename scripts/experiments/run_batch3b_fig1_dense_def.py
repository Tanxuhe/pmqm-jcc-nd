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
RESULTS = PROJECT / "results_batch3b"
RUNS = RESULTS / "runs" / "fig1_dense_def"
SOURCE_TABLE4 = PROJECT / "results_batch3a" / "table4_dense_raw.csv"
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
LIMIT = 900.0
CSV_PATH = RESULTS / "fig1_dense_def_supplement.csv"
COLUMNS = ("instance", "n_nodes", "n_arcs", "n_commodities", "n_scenarios", "A_K_S_product",
           "method", "total_time_s", "bc_nodes", "final_status", "final_best_bound",
           "final_incumbent", "final_gap_pct", "open_arcs_ratio", "error")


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


def atomic_csv(rows: list[dict]) -> None:
    temporary = CSV_PATH.with_name(CSV_PATH.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, CSV_PATH)


def legal_result(path: Path, metadata: dict) -> dict | None:
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if payload.get("_fig1_def") == metadata else None
    except (OSError, ValueError, TypeError):
        return None


def main() -> None:
    if not EXE.is_file():
        raise FileNotFoundError(EXE)
    source_rows = list(csv.DictReader(SOURCE_TABLE4.open(encoding="utf-8-sig")))
    eligible = []
    for row in source_rows:
        if row["method"] != "def_benders":
            continue
        n_arcs, n_commodities, n_scenarios = int(row["n_arcs"]), int(row["n_commodities"]), int(row["n_scenarios"])
        product = n_arcs * n_commodities * n_scenarios
        if product <= 1_500_000:
            eligible.append({"instance": row["instance"], "n_nodes": int(row["n_nodes"]),
                             "n_arcs": n_arcs, "n_commodities": n_commodities,
                             "n_scenarios": n_scenarios, "product": product})
    if len(eligible) != 4:
        raise RuntimeError(f"Expected four dense DEF-eligible gaps, found {len(eligible)}")
    RUNS.mkdir(parents=True, exist_ok=True)
    rows = []
    for index, case in enumerate(eligible, 1):
        input_path = DATA / case["instance"]
        metadata = {"instance": case["instance"], "input_sha256": sha256(input_path),
                    "solver_sha256": sha256(EXE), "method": "def", "threads": 4,
                    "timelimit_s": LIMIT, "watchdog_s": 990.0,
                    "A_K_S_product": case["product"]}
        cache = RUNS / f"{Path(case['instance']).stem}__def.json"
        payload = legal_result(cache, metadata)
        if payload is None:
            with tempfile.TemporaryDirectory(prefix="jcc_batch3b_def_dense_") as temp:
                out = Path(temp) / "solver.json"
                cmd = [str(EXE), "--input", str(input_path), "--method", "def",
                       "--threads", "4", "--timelimit", "900", "--forcing", "none",
                       "--json-out", str(out)]
                start = time.perf_counter()
                try:
                    process = subprocess.run(cmd, cwd=PROJECT, capture_output=True, text=True, timeout=990.0)
                    result = json.loads(out.read_text(encoding="utf-8")) if out.is_file() else {}
                    if process.returncode != 0 or not result:
                        result["status"] = "PROCESS_ERROR"
                        result["error"] = (process.stderr or process.stdout or "missing solver JSON")[-3000:]
                    result.setdefault("total_time_s", time.perf_counter() - start)
                except subprocess.TimeoutExpired as error:
                    result = {"status": "EXTERNAL_TIMEOUT", "has_incumbent": False,
                              "total_time_s": time.perf_counter() - start,
                              "error": "990s watchdog expired"}
            payload = {"_fig1_def": metadata, "solver_result": result}
            atomic_json(cache, payload)
            print(f"[FIG1 DEF {index}/4] {case['instance']} {result.get('status')} "
                  f"time={result.get('total_time_s')} gap={result.get('gap_pct')}", flush=True)
        result = payload["solver_result"]
        has_incumbent = bool(result.get("has_incumbent", False))
        rows.append({"instance": case["instance"], "n_nodes": case["n_nodes"],
            "n_arcs": case["n_arcs"], "n_commodities": case["n_commodities"],
            "n_scenarios": case["n_scenarios"], "A_K_S_product": case["product"],
            "method": "def", "total_time_s": result.get("total_time_s"),
            "bc_nodes": result.get("bc_nodes"), "final_status": result.get("status"),
            "final_best_bound": result.get("best_bound"),
            "final_incumbent": result.get("incumbent") if has_incumbent else None,
            "final_gap_pct": result.get("gap_pct") if has_incumbent else None,
            "open_arcs_ratio": result.get("open_arcs_ratio") if has_incumbent else None,
            "error": result.get("error", "")})
        atomic_csv(rows)
    print("FIGURE1 DENSE CLASSIC-DEF SUPPLEMENT COMPLETE: 4/4", flush=True)


if __name__ == "__main__":
    main()
