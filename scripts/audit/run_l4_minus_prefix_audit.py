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
import sys
import subprocess
import time
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
EXE = PROJECT / "build" / "release" / "jcc_solver.exe"
RESULTS = PROJECT / "results_batch3b" / "final_freeze_diag"
PREFIX_LIFTING = int(sys.argv[1]) if len(sys.argv) > 1 else 0
if PREFIX_LIFTING not in (0, 1):
    raise ValueError("optional positional prefix-lifting value must be 0 or 1")
RUNS = RESULTS / ("l4_minus_prefix_runs" if PREFIX_LIFTING == 0 else "l4_prefix1_control_runs")
EXPECTED_EXE_SHA256 = "4f584e3d8387acb6c2ee71eb8d70ed570a092615076524e441904c46e9a838d5"
CASES = [
    ("r04_9_S1000.jcc", "data_jcc_batch1"),
    ("r06_9_S512.jcc", "data_jcc_batch1"),
    ("r07_7_S512.jcc", "data_jcc_batch1"),
    ("r12_7_S1000.jcc", "data_jcc_batch1"),
    ("abilene_S512.jcc", "data_jcc_batch2_sndlib"),
    ("nobel_us_S512.jcc", "data_jcc_batch2_sndlib"),
    ("atlanta_S512.jcc", "data_jcc_batch2_sndlib"),
    ("geant_S256.jcc", "data_jcc_batch2_sndlib"),
]
COLUMNS = [
    "instance", "n_nodes", "n_arcs", "n_commodities", "n_scenarios",
    "method", "prefix_lifting", "threads", "affinity_mask", "status",
    "total_time_s", "bc_time_s", "bc_nodes", "root_lp_final",
    "flowmis_lp_calls", "avg_flowmis_lp_ms", "mqm_q_cuts", "mqm_mix_cuts",
    "ray_pool_hits", "best_bound", "incumbent", "gap_pct", "error",
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(path)


def atomic_csv(rows: list[dict]) -> None:
    destination = RESULTS / ("l4_minus_prefix_raw.csv" if PREFIX_LIFTING == 0 else "l4_prefix1_control_raw.csv")
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(destination)


def dimensions(path: Path) -> tuple[int, int, int, int]:
    with path.open(encoding="utf-8") as stream:
        header = stream.readline().split()
    if len(header) != 8 or header[0] != "JCC_V1":
        raise ValueError(f"invalid JCC header: {path}")
    return int(header[2]), int(header[3]), int(header[4]), int(header[5])


def main() -> None:
    if sha256(EXE) != EXPECTED_EXE_SHA256:
        raise RuntimeError("frozen jcc_solver.exe SHA-256 changed; refusing experiment")
    RUNS.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for index, (filename, folder) in enumerate(CASES, 1):
        source = PROJECT / folder / filename
        n_nodes, n_arcs, n_commodities, n_scenarios = dimensions(source)
        out_path = RUNS / f"{source.stem}__l4_minus_prefix.json"
        command = [
            str(EXE), "--input", str(source), "--method", "par_mqm_full",
            "--forcing", "none", "--relax-depth", "-1",
            "--conditional-mean", "1", "--root-mqm-warmup", "1",
            "--ray-pool", "0", "--truncation", "1", "--node-cuts", "1",
            "--prefix-lifting", str(PREFIX_LIFTING), "--threads", "4", "--timelimit", "900",
            "--json-out", str(out_path),
        ]
        started = time.perf_counter()
        try:
            process = subprocess.run(command, cwd=PROJECT, capture_output=True,
                                     text=True, timeout=945.0)
            if out_path.is_file():
                result = json.loads(out_path.read_text(encoding="utf-8"))
            else:
                result = {}
            if process.returncode != 0 or not result:
                result["status"] = "PROCESS_ERROR"
                result["error"] = (process.stderr or process.stdout or "missing JSON")[-3000:]
            result.setdefault("total_time_s", time.perf_counter() - started)
            output_text = process.stdout or ""
        except subprocess.TimeoutExpired as error:
            result = {"instance": source.stem, "method": "par_mqm_full",
                      "status": "EXTERNAL_TIMEOUT", "has_incumbent": False,
                      "total_time_s": time.perf_counter() - started,
                      "error": "945s watchdog expired"}
            output_text = str(error)
        row = {
            "instance": filename, "n_nodes": n_nodes, "n_arcs": n_arcs,
            "n_commodities": n_commodities, "n_scenarios": n_scenarios,
            "method": "par_mqm_full", "prefix_lifting": 0, "threads": 4,
            "affinity_mask": "0x55", "status": result.get("status"),
            "total_time_s": result.get("total_time_s"),
            "bc_time_s": result.get("bc_time_s"), "bc_nodes": result.get("bc_nodes"),
            "root_lp_final": result.get("root_lp_final"),
            "flowmis_lp_calls": result.get("flowmis_lp_calls"),
            "avg_flowmis_lp_ms": result.get("avg_flowmis_lp_ms"),
            "mqm_q_cuts": result.get("mqm_q_cuts"),
            "mqm_mix_cuts": result.get("mqm_mix_cuts"),
            "ray_pool_hits": result.get("ray_pool_hits"),
            "best_bound": result.get("best_bound"),
            "incumbent": result.get("incumbent") if result.get("has_incumbent") else None,
            "gap_pct": result.get("gap_pct") if result.get("has_incumbent") else None,
            "error": result.get("error", ""),
        }
        rows.append(row)
        atomic_csv(rows)
        atomic_json(out_path, {
            "audit": {
                "source_file": str(source), "source_sha256": sha256(source),
                "solver_sha256": sha256(EXE), "threads": 4,
                "affinity_mask": "0x55", "timelimit_s": 900.0,
                "method": "par_mqm_full", "forcing": "none", "relax_depth": -1,
                "conditional_mean": 1, "root_mqm_warmup": 1,
            "ray_pool": 0, "truncation": 1, "node_cuts": 1,
                "prefix_lifting": PREFIX_LIFTING,
            },
            "solver_result": result,
            "stdout_tail": output_text[-3000:],
        })
        print(f"[L4-PREFIX {PREFIX_LIFTING} {index}/8] {filename} {row['status']} "
              f"time={row['total_time_s']} gap={row['gap_pct']}", flush=True)
    print(f"L4_PREFIX_{PREFIX_LIFTING}_COMPLETE: 8/8", flush=True)


if __name__ == "__main__":
    main()
