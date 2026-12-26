from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

import itertools
import json
import math
import statistics
from pathlib import Path

from run_batch1_canadr import (
    DATA, EXE, MANIFEST, METHODS, RESULTS, THREADS, LIMIT, atomic_write_csv,
    load_legal_cache, sha256_file,
)

CORE = ("wouda24", "luedtke14_base", "pmqm_frozen")
LABELS = {
    "wouda24": "Wouda24", "luedtke14_base": "Luedtke14 base", "pmqm_frozen": "PMQM frozen",
    "def": "DEF",
}


def finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def is_optimal(row: dict) -> bool:
    return "integer optimal" in str(row.get("final_status", "")).lower()


def sgm(values, shift: float) -> float | None:
    clean = [finite(value) for value in values]
    clean = [max(0.0, value) for value in clean if value is not None]
    if not clean:
        return None
    return math.exp(statistics.mean(math.log(value + shift) for value in clean)) - shift


def valid_for_timing(row: dict) -> bool:
    status = str(row.get("final_status", ""))
    return status not in {"NOT_RUN", "PROCESS_ERROR", "NO_JSON", "SKIPPED_DEF_SIZE_CAP", ""}


def timing(row: dict) -> float | None:
    if not valid_for_timing(row):
        return None
    value = finite(row.get("total_time_s"))
    if value is None:
        value = LIMIT
    status = str(row.get("final_status", "")).lower()
    if "time limit" in status or status == "external_timeout":
        return min(LIMIT, max(0.0, value))
    return max(0.0, value)


def paired_speedup(rows: list[dict], left: str, right: str) -> tuple[float | None, int]:
    by_key = {(row["instance"], row["method"]): row for row in rows}
    ratios = []
    for instance in sorted({row["instance"] for row in rows}):
        a = by_key.get((instance, left))
        b = by_key.get((instance, right))
        if a is None or b is None:
            continue
        ta, tb = timing(a), timing(b)
        if ta is not None and tb is not None:
            ratios.append((ta + 1.0) / (tb + 1.0))
    return (math.exp(statistics.mean(math.log(x) for x in ratios)) if ratios else None, len(ratios))


def median_raw_speedup(rows: list[dict], numerator: str, denominator: str) -> tuple[float | None, int]:
    by_key = {(row["instance"], row["method"]): row for row in rows}
    ratios = []
    for instance in sorted({row["instance"] for row in rows}):
        a = by_key.get((instance, numerator))
        b = by_key.get((instance, denominator))
        if a is None or b is None:
            continue
        ta, tb = timing(a), timing(b)
        if ta is not None and tb is not None:
            ratios.append((ta + 1e-9) / (tb + 1e-9))
    return (statistics.median(ratios) if ratios else None, len(ratios))


def method_summary(rows: list[dict], method: str, denominator: int) -> dict:
    selected = [row for row in rows if row["method"] == method]
    valid = [row for row in selected if valid_for_timing(row)]
    times = [value for row in valid if (value := timing(row)) is not None]
    nodes = [value for row in valid if (value := finite(row.get("bc_nodes"))) is not None]
    calls = [value for row in valid if (value := finite(row.get("flowmis_lp_calls"))) is not None]
    gaps = [value for row in valid if (value := finite(row.get("final_gap_pct"))) is not None]
    return {
        "method": method,
        "n_runs": sum(valid_for_timing(row) for row in selected),
        "n_total": denominator,
        "n_optimal": sum(is_optimal(row) for row in selected),
        "sgm_time_s_shift1": sgm(times, 1.0),
        "sgm_nodes_shift10": sgm(nodes, 10.0),
        "avg_flowmis_lp_calls": statistics.mean(calls) if calls else None,
        "avg_final_gap_pct": statistics.mean(gaps) if gaps else None,
        "gap_n": len(gaps),
    }


def group_summary(rows: list[dict], instances: list[dict]) -> dict:
    out = {method: method_summary(rows, method, len(instances)) for method in METHODS}
    for method in METHODS:
        out[method]["sgm_speedup_vs_wouda24"] = (
            paired_speedup(rows, "wouda24", "pmqm_frozen")[0] if method == "pmqm_frozen" else None)
        out[method]["sgm_speedup_vs_luedtke14_base"] = (
            paired_speedup(rows, "luedtke14_base", "pmqm_frozen")[0] if method == "pmqm_frozen" else None)
    return out


def pairwise_wtl(rows: list[dict]) -> list[dict]:
    by_key = {(row["instance"], row["method"]): row for row in rows}
    instances = sorted({row["instance"] for row in rows})
    report = []
    for first, second in itertools.combinations(METHODS, 2):
        wins = ties = losses = 0
        paired = 0
        for instance in instances:
            a, b = by_key.get((instance, first)), by_key.get((instance, second))
            if a is None or b is None:
                continue
            ta, tb = timing(a), timing(b)
            if ta is None or tb is None:
                continue
            paired += 1
            difference = ta - tb
            relative = abs(difference) / max(abs(ta), abs(tb), 1e-12)
            if abs(difference) < 0.1 or relative < 0.05:
                ties += 1
            elif difference < 0:
                wins += 1
            else:
                losses += 1
        report.append({"first": first, "second": second, "paired": paired,
                       "wins_first": wins, "ties": ties, "wins_second": losses})
    return report


def audit_correctness(rows: list[dict]) -> dict:
    by_instance: dict[str, list[dict]] = {}
    for row in rows:
        if is_optimal(row) and finite(row.get("final_incumbent")) is not None:
            by_instance.setdefault(row["instance"], []).append(row)
    comparisons = []
    failures = []
    for instance, proven in sorted(by_instance.items()):
        if len(proven) < 2:
            continue
        values = [float(row["final_incumbent"]) for row in proven]
        relative_spread = (max(values) - min(values)) / max(1.0, max(abs(x) for x in values))
        entry = {"instance": instance, "methods": [row["method"] for row in proven],
                 "incumbents": values, "relative_spread": relative_spread,
                 "pass": relative_spread <= 1e-3}
        comparisons.append(entry)
        if not entry["pass"]:
            failures.append(entry)
    all_statuses = [str(row.get("final_status", "")) for row in rows]
    return {
        "instances_with_multiple_proofs": len(comparisons), "all_consistent": len(failures) == 0,
        "max_relative_spread": max((item["relative_spread"] for item in comparisons), default=None),
        "exceptions": failures,
        "external_timeout_total": sum(status == "EXTERNAL_TIMEOUT" for status in all_statuses),
        "external_timeout_core": sum(status == "EXTERNAL_TIMEOUT" and row["method"] in CORE
                                      for status, row in zip(all_statuses, rows)),
        "process_error_total": sum(status == "PROCESS_ERROR" for status in all_statuses),
        "process_error_core": sum(status == "PROCESS_ERROR" and row["method"] in CORE
                                   for status, row in zip(all_statuses, rows)),
    }


def build_rows(manifest: dict) -> list[dict]:
    solver_hash = sha256_file(EXE)
    rows = []
    for instance in manifest["instances"]:
        for method in METHODS:
            payload = load_legal_cache(instance, method, solver_hash)
            result = payload["solver_result"] if payload else {"status": "NOT_RUN"}
            has_incumbent = bool(result.get("has_incumbent", False))
            rows.append({
                "family": instance["family"], "topology": instance["topology"],
                "instance": instance["instance"], "n_nodes": instance["n_nodes"],
                "n_arcs": instance["n_arcs"], "n_commodities": instance["n_commodities"],
                "n_scenarios": instance["n_scenarios"], "method": method,
                "root_lp_base": result.get("root_lp_base"), "root_lp_final": result.get("root_lp_final"),
                "root_warm_s": result.get("root_warm_s"), "bc_time_s": result.get("bc_time_s"),
                "total_time_s": result.get("total_time_s"), "bc_nodes": result.get("bc_nodes"),
                "flowmis_lp_calls": result.get("flowmis_lp_calls"),
                "avg_flowmis_lp_ms": result.get("avg_flowmis_lp_ms"),
                "mqm_q_cuts": result.get("mqm_q_cuts"), "mqm_mix_cuts": result.get("mqm_mix_cuts"),
                "final_status": result.get("status", "NO_JSON"),
                "final_best_bound": result.get("best_bound"),
                "final_incumbent": result.get("incumbent") if has_incumbent else None,
                "final_gap_pct": result.get("gap_pct") if has_incumbent else None,
                "open_arcs_ratio": result.get("open_arcs_ratio") if has_incumbent else None,
                "error": result.get("error", ""),
            })
    return rows


def fmt(value, digits: int = 3) -> str:
    number = finite(value)
    return "—" if number is None else f"{number:.{digits}f}"


def md_method_table(title: str, groups: list[tuple[str, list[dict], list[dict]]]) -> list[str]:
    lines = [f"## {title}", "",
             "|group|method|#Opt|SGM Time (s)|SGM Nodes|Avg FlowMIS LPs|Avg final gap %|PMQM SGM speedup vs Wouda24|PMQM SGM speedup vs Luedtke14|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, rows, instances in groups:
        summaries = group_summary(rows, instances)
        for method in METHODS:
            item = summaries[method]
            lines.append("|" + "|".join((
                label, LABELS[method], f"{item['n_optimal']}/{item['n_total']}",
                fmt(item["sgm_time_s_shift1"]), fmt(item["sgm_nodes_shift10"]),
                fmt(item["avg_flowmis_lp_calls"]), fmt(item["avg_final_gap_pct"]),
                fmt(item["sgm_speedup_vs_wouda24"]), fmt(item["sgm_speedup_vs_luedtke14_base"]),
            )) + "|")
    return lines


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = build_rows(manifest)
    RESULTS.mkdir(parents=True, exist_ok=True)
    atomic_write_csv(RESULTS / "batch1_raw_results.csv", rows)
    families = sorted({item["family"] for item in manifest["instances"]})
    table2a_groups = []
    table2b_groups = []
    for family in families:
        instances = [item for item in manifest["instances"] if item["family"] == family]
        names = {item["instance"] for item in instances}
        table2a_groups.append((family, [row for row in rows if row["instance"] in names], instances))
    for scenario_count in (256, 512, 1000):
        instances = [item for item in manifest["instances"] if item["n_scenarios"] == scenario_count]
        names = {item["instance"] for item in instances}
        table2b_groups.append((f"S={scenario_count}", [row for row in rows if row["instance"] in names], instances))
    all_instances = manifest["instances"]
    table2a_groups.append(("ALL", rows, all_instances))
    table2b_groups.append(("ALL", rows, all_instances))

    core_rows = [row for row in rows if row["method"] in CORE]
    completed_core = [row for row in core_rows if valid_for_timing(row)]
    by_instance_core: dict[str, list[dict]] = {}
    for row in core_rows:
        by_instance_core.setdefault(row["instance"], []).append(row)
    hard_names = []
    for instance, matched in by_instance_core.items():
        if len(matched) != len(CORE) or not all(valid_for_timing(row) for row in matched):
            continue
        if any((timing(row) or 0.0) >= 2.0 or not is_optimal(row) for row in matched):
            hard_names.append(instance)
    hard_rows = [row for row in rows if row["instance"] in set(hard_names)]
    hard_summaries = {method: method_summary(hard_rows, method, len(hard_names)) for method in METHODS}
    hard_speedups = {
        "pmqm_vs_wouda24": paired_speedup(hard_rows, "wouda24", "pmqm_frozen"),
        "pmqm_vs_luedtke14_base": paired_speedup(hard_rows, "luedtke14_base", "pmqm_frozen"),
        "pmqm_vs_def": paired_speedup(hard_rows, "def", "pmqm_frozen"),
    }
    correctness = audit_correctness(rows)
    def_rows = [row for row in rows if row["method"] == "def"]
    def_ran = [row for row in def_rows if str(row["final_status"]) != "SKIPPED_DEF_SIZE_CAP" and
               str(row["final_status"]) != "NOT_RUN"]
    def_gaps = [float(row["final_gap_pct"]) for row in def_ran
                if finite(row.get("final_gap_pct")) is not None]
    def_speedup, def_paired = median_raw_speedup(rows, "def", "pmqm_frozen")
    def_audit = {
        "eligible_instances": sum(item["n_arcs"] * item["n_commodities"] * item["n_scenarios"] <= 1_500_000
                                   for item in manifest["instances"]),
        "skipped_size_cap": sum(row["final_status"] == "SKIPPED_DEF_SIZE_CAP" for row in def_rows),
        "def_arms_run": len(def_ran), "def_proved": sum(is_optimal(row) for row in def_ran),
        "avg_final_gap_pct_available": statistics.mean(def_gaps) if def_gaps else None,
        "median_def_over_pmqm_speedup": def_speedup,
        "paired_speedup_cases": def_paired,
    }
    tables = {
        "benchmark": "Canad-R Batch 1",
        "run_progress": {"total_arms": len(rows), "completed_arms": sum(valid_for_timing(row) or
                         row["final_status"] == "SKIPPED_DEF_SIZE_CAP" for row in rows),
                         "not_run_arms": sum(row["final_status"] == "NOT_RUN" for row in rows)},
        "definitions": {
            "sgm_time": "exp(mean(log(min(elapsed_s, 900)+1)))-1; only completed non-process-error runs",
            "sgm_nodes": "exp(mean(log(bc_nodes+10)))-10",
            "sgm_speedup": "geometric mean of paired (baseline_time+1)/(PMQM_time+1)",
            "right_censoring": "time-limit and external watchdog rows are capped at 900s for timing metrics",
            "optimal": "status text contains 'integer optimal' (includes tolerance status)",
        },
        "correctness_audit": correctness,
        "table2a_by_family": {label: group_summary(group_rows, instances)
                              for label, group_rows, instances in table2a_groups},
        "table2b_by_scenarios": {label: group_summary(group_rows, instances)
                                 for label, group_rows, instances in table2b_groups},
        "table2c_hard_cases": {
            "definition": "fully observed on all three decomposition arms and at least one arm took >=2s or did not prove optimality",
            "n_hard": len(hard_names), "instances": sorted(hard_names),
            "method_summaries": hard_summaries, "pmqm_speedups": hard_speedups,
            "pairwise_win_tie_loss": pairwise_wtl(hard_rows),
        },
        "def_audit": def_audit,
        "rows": rows,
    }
    out_json = RESULTS / "batch1_summary_tables.json"
    temporary = out_json.with_name(out_json.name + ".tmp")
    temporary.write_text(json.dumps(tables, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(out_json)

    report = [
        "# Batch 1: Canad-R formal experiment report", "",
        f"- Instances: {len(manifest['instances'])}; arms represented: {len(rows)}/216; completed: {tables['run_progress']['completed_arms']}; pending: {tables['run_progress']['not_run_arms']}",
        f"- Solver: `{EXE.name}` SHA-256 `{sha256_file(EXE)}`; 4 threads, 0x55 P-core binding, CPLEX limit 900 s; outer watchdog 945 s for decomposition / 990 s for DEF.",
        "- Scenario protocol: seed 42, correlated lognormal CV 0.25, rho 0.5, alpha 0.10; generated from the frozen local Canad-R source files.",
        "- Timing statistics use the measured solver wall time, capped at 900 s for time-limit and external-watchdog rows. SGM Time uses shift 1 s; SGM Nodes uses shift 10; paired SGM speedup is the geometric mean of `(baseline + 1)/(PMQM + 1)`.",
        "- `#Opt` counts both integer optimal and integer optimal tolerance statuses. Avg final gap is averaged over runs with an incumbent and reported with an available-case denominator in the JSON.", "",
        "## Global correctness and execution audit", "",
        f"- Instances with >=2 proven objective values: {correctness['instances_with_multiple_proofs']}; all pairwise objective spreads <=1e-3: **{correctness['all_consistent']}**; maximum relative spread: {fmt(correctness['max_relative_spread'], 6)}.",
        f"- `EXTERNAL_TIMEOUT`: {correctness['external_timeout_total']} total, {correctness['external_timeout_core']} among the three decomposition arms.",
        f"- `PROCESS_ERROR`: {correctness['process_error_total']} total, {correctness['process_error_core']} among the three decomposition arms.",
    ]
    if correctness["exceptions"]:
        report += ["", "Objective consistency exceptions:"]
        for item in correctness["exceptions"]:
            report.append(f"- `{item['instance']}` methods {item['methods']}: values={item['incumbents']}, relative spread={item['relative_spread']:.6g}.")
    report += ["", "## Table 2A: by family", ""]
    report += md_method_table("Table 2A: family results", table2a_groups)
    report += ["", "## Table 2B: by scenario count", ""]
    report += md_method_table("Table 2B: scenario-size results", table2b_groups)
    report += ["", "## Table 2C: hard-case subset", "",
               f"- Hard-case definition: all three decomposition-arm results are available and at least one took >=2.0 s or failed to prove optimality. `#Hard = {len(hard_names)}`.",
               "", "|method|#Opt/#Hard|SGM Time (s)|SGM Nodes|Avg FlowMIS LPs|Avg final gap %|", "|---|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        item = hard_summaries[method]
        report.append("|" + "|".join((LABELS[method], f"{item['n_optimal']}/{len(hard_names)}",
            fmt(item["sgm_time_s_shift1"]), fmt(item["sgm_nodes_shift10"]),
            fmt(item["avg_flowmis_lp_calls"]), fmt(item["avg_final_gap_pct"]))) + "|")
    report += ["", "PMQM paired SGM speedups on the hard subset: " + "; ".join(
        f"vs {base} = {fmt(value[0])} (n={value[1]})" for base, value in (
            ("Wouda24", hard_speedups["pmqm_vs_wouda24"]),
            ("Luedtke14 base", hard_speedups["pmqm_vs_luedtke14_base"]),
            ("DEF", hard_speedups["pmqm_vs_def"]))), "",
        "### Pairwise Win / Tie / Loss counts (runtime)", "",
        "Tie means absolute difference <0.1 s or relative difference <5%; each line counts matched instances.",
        "", "|first method|second method|paired|first wins|ties|second wins|", "|---|---|---:|---:|---:|---:|"]
    for item in tables["table2c_hard_cases"]["pairwise_win_tie_loss"]:
        report.append("|" + "|".join((LABELS[item["first"]], LABELS[item["second"]], str(item["paired"]),
                                       str(item["wins_first"]), str(item["ties"]), str(item["wins_second"]))) + "|")
    report += ["", "## DEF subset audit", "",
               f"- DEF eligible by size cap: {def_audit['eligible_instances']}/54; skipped: {def_audit['skipped_size_cap']}; run records: {def_audit['def_arms_run']}; proved: {def_audit['def_proved']}.",
               f"- Mean final gap over DEF runs with an incumbent: {fmt(def_audit['avg_final_gap_pct_available'])}%; median raw runtime ratio DEF/PMQM: {fmt(def_audit['median_def_over_pmqm_speedup'])} (n={def_audit['paired_speedup_cases']}).", "",
               "## Topology and precheck manifest", "",
               "|family|topology|V/A/K|feasible S=1000|ratio|top 10|rank 101|source SHA-256|", "|---|---|---|---:|---:|---|---|---|"]
    for item in manifest.get("topologies", []):
        dims = "/".join(str(value) for value in item["dimensions_V_A_K"])
        report.append("|" + "|".join((item["family"], item["source_file"], dims,
            str(item["full_open_feasible_scenarios"]), fmt(item["full_open_feasible_ratio"], 4),
            str(item["precheck_top_10_all_feasible"]), str(item["precheck_rank_101_feasible"]),
            item["source_sha256"])) + "|")
    report += ["", "All 18 selected topologies pass the chance-feasibility gate (at least 900/1000 full-open scenarios feasible). R05 `.7/.9` and R12 `.7/.9` each have 999/1000 feasible; their one infeasible scenario is among the ten largest total-demand scenarios, while the rank-101 pressure scenario is feasible. This is within the `K_alpha=100` allowed violation count.", ""]
    report += ["## Notes on incomplete runs", "",
               "The CSV and this report are refreshed from legal per-arm JSON checkpoints. `NOT_RUN` rows remain until their sequential solver arm completes; rerunning `run_batch1_canadr.py` validates the saved run specification and resumes from the next missing arm.", ""]
    (RESULTS / "BATCH1_CANADR_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {out_json} and {RESULTS / 'BATCH1_CANADR_REPORT.md'}; "
          f"completed {tables['run_progress']['completed_arms']}/216; hard cases={len(hard_names)}")


if __name__ == "__main__":
    main()
