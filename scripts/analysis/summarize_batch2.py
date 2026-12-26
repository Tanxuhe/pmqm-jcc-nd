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

from run_batch2_sndlib import (
    DATA, EXE, FORMAL_METHODS, GATE_METHODS, MANIFEST, RESULTS,
    atomic_csv, load_cache, sha256_file,
)

LABELS = {"def": "DEF", "wouda24": "Wouda24", "luedtke14_base": "Luedtke14-Base",
          "pmqm_frozen": "PMQM-Frozen"}
CORE = ("wouda24", "luedtke14_base", "pmqm_frozen")
LIMIT = 900.0


def finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def is_optimal(row: dict) -> bool:
    return "integer optimal" in str(row.get("final_status", "")).lower()


def valid_run(row: dict) -> bool:
    return str(row.get("final_status", "")) not in {
        "", "NOT_RUN", "NO_JSON", "PROCESS_ERROR", "SKIPPED_DEF_SIZE_CAP",
    }


def elapsed(row: dict) -> float | None:
    if not valid_run(row):
        return None
    value = finite(row.get("total_time_s"))
    return min(LIMIT, max(0.0, value if value is not None else LIMIT))


def sgm(values: list[float], shift: float) -> float | None:
    if not values:
        return None
    return math.exp(statistics.mean(math.log(max(0.0, value) + shift) for value in values)) - shift


def paired_sgm_speedup(rows: list[dict], baseline: str, proposed: str) -> tuple[float | None, int]:
    by_key = {(row["instance"], row["method"]): row for row in rows}
    ratios = []
    for instance in sorted({row["instance"] for row in rows}):
        b = by_key.get((instance, baseline))
        p = by_key.get((instance, proposed))
        if b is None or p is None:
            continue
        tb, tp = elapsed(b), elapsed(p)
        if tb is not None and tp is not None:
            ratios.append((min(tb, LIMIT) + 1.0) / (min(tp, LIMIT) + 1.0))
    return (math.exp(statistics.mean(math.log(value) for value in ratios)) if ratios else None, len(ratios))


def method_summary(rows: list[dict], method: str, denominator: int) -> dict:
    selected = [row for row in rows if row["method"] == method]
    timed = [row for row in selected if elapsed(row) is not None]
    times = [elapsed(row) for row in timed]
    nodes = [value for row in timed if (value := finite(row.get("bc_nodes"))) is not None]
    calls = [value for row in timed if (value := finite(row.get("flowmis_lp_calls"))) is not None]
    gaps = [value for row in timed if (value := finite(row.get("final_gap_pct"))) is not None]
    return {
        "method": method, "n_runs": len(timed), "n_total": denominator,
        "n_optimal": sum(is_optimal(row) for row in selected),
        "n_with_incumbent": len(gaps),
        "sgm_time_s_shift1": sgm(times, 1.0),
        "sgm_nodes_shift10": sgm(nodes, 10.0),
        "avg_flowmis_lp_calls": statistics.mean(calls) if calls else None,
        "avg_final_gap_pct": statistics.mean(gaps) if gaps else None,
        "gap_denominator": len(gaps),
    }


def consistency_audit(rows: list[dict]) -> dict:
    by_instance: dict[str, list[dict]] = {}
    for row in rows:
        if is_optimal(row) and finite(row.get("final_incumbent")) is not None:
            by_instance.setdefault(row["instance"], []).append(row)
    checked, exceptions = [], []
    for instance, proof_rows in sorted(by_instance.items()):
        if len(proof_rows) < 2:
            continue
        values = [float(row["final_incumbent"]) for row in proof_rows]
        spread = (max(values) - min(values)) / max(1.0, max(abs(value) for value in values))
        entry = {"instance": instance, "methods": [row["method"] for row in proof_rows],
                 "incumbents": values, "max_relative_difference": spread, "pass": spread <= 1e-3}
        checked.append(entry)
        if not entry["pass"]:
            exceptions.append(entry)
    return {"instances_with_two_or_more_proofs": len(checked), "all_consistent": not exceptions,
            "max_relative_difference": max((item["max_relative_difference"] for item in checked), default=None),
            "exceptions": exceptions}


def compare_pair(first: dict, second: dict) -> str | None:
    if not valid_run(first) or not valid_run(second):
        return None
    first_opt, second_opt = is_optimal(first), is_optimal(second)
    if first_opt != second_opt:
        return "first" if first_opt else "second"
    if first_opt and second_opt:
        t1, t2 = elapsed(first), elapsed(second)
        if t1 is None or t2 is None:
            return "tie"
        difference = t1 - t2
        relative = abs(difference) / max(abs(t1), abs(t2), 1e-12)
        if abs(difference) < 0.1 or relative < 0.05:
            return "tie"
        return "first" if difference < 0 else "second"
    incumbent1 = finite(first.get("final_incumbent")) is not None
    incumbent2 = finite(second.get("final_incumbent")) is not None
    if incumbent1 != incumbent2:
        return "first" if incumbent1 else "second"
    if not incumbent1:
        return "tie"
    gap1, gap2 = finite(first.get("final_gap_pct")), finite(second.get("final_gap_pct"))
    if gap1 is None or gap2 is None:
        return "tie"
    difference = gap1 - gap2
    if abs(difference) < 0.5:
        return "tie"
    return "first" if difference < 0 else "second"


def pairwise_wtl(rows: list[dict]) -> list[dict]:
    by_key = {(row["instance"], row["method"]): row for row in rows}
    instances = sorted({row["instance"] for row in rows})
    output = []
    for first_method, second_method in itertools.combinations(FORMAL_METHODS, 2):
        first_wins = ties = second_wins = 0
        for instance in instances:
            a = by_key.get((instance, first_method))
            b = by_key.get((instance, second_method))
            if a is None or b is None:
                continue
            verdict = compare_pair(a, b)
            if verdict is None:
                continue
            if verdict == "first":
                first_wins += 1
            elif verdict == "second":
                second_wins += 1
            else:
                ties += 1
        output.append({"first": first_method, "second": second_method,
                       "paired": first_wins + ties + second_wins,
                       "wins_first": first_wins, "ties": ties, "wins_second": second_wins})
    return output


def build_rows(manifest: dict) -> list[dict]:
    solver_hash = sha256_file(EXE)
    rows = []
    for instance in manifest["instances"]:
        methods = GATE_METHODS if instance["instance"] == "polska_S10.jcc" else FORMAL_METHODS
        for method in methods:
            payload = load_cache(instance, method, solver_hash)
            result = payload["solver_result"] if payload else {"status": "NOT_RUN"}
            has_incumbent = bool(result.get("has_incumbent", False))
            rows.append({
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
            })
    return rows


def fmt(value, digits: int = 3) -> str:
    number = finite(value)
    return "—" if number is None else f"{number:.{digits}f}"


def group_summary(rows: list[dict], instances: list[dict]) -> dict:
    summaries = {method: method_summary(rows, method, len(instances)) for method in FORMAL_METHODS}
    for method in FORMAL_METHODS:
        summaries[method]["paired_sgm_speedup_vs_wouda24"] = (
            paired_sgm_speedup(rows, "wouda24", "pmqm_frozen")[0] if method == "pmqm_frozen" else None)
        summaries[method]["paired_sgm_speedup_vs_luedtke14_base"] = (
            paired_sgm_speedup(rows, "luedtke14_base", "pmqm_frozen")[0] if method == "pmqm_frozen" else None)
    return summaries


def table_summary_lines(title: str, groups: list[tuple[str, list[dict], list[dict]]]) -> list[str]:
    lines = [f"## {title}", "",
             "|group|method|#Opt|SGM Time (s)|SGM Nodes|Avg FlowMIS LPs|Avg Final Gap % (incumbents)|PMQM paired SGM speedup vs Wouda24|vs Luedtke14-Base|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for label, rows, instances in groups:
        summary = group_summary(rows, instances)
        for method in FORMAL_METHODS:
            item = summary[method]
            gap = (f"{fmt(item['avg_final_gap_pct'])} ({item['gap_denominator']})"
                   if item["avg_final_gap_pct"] is not None else "— (0)")
            lines.append("|" + "|".join((
                label, LABELS[method], f"{item['n_optimal']}/{item['n_total']}",
                fmt(item["sgm_time_s_shift1"]), fmt(item["sgm_nodes_shift10"]),
                fmt(item["avg_flowmis_lp_calls"]), gap,
                fmt(item["paired_sgm_speedup_vs_wouda24"]),
                fmt(item["paired_sgm_speedup_vs_luedtke14_base"]),
            )) + "|")
    return lines


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    rows = build_rows(manifest)
    RESULTS.mkdir(parents=True, exist_ok=True)
    atomic_csv(RESULTS / "batch2_raw_results.csv", rows)
    formal_instances = [item for item in manifest["instances"] if item["instance"] != "polska_S10.jcc"]
    formal_names = {item["instance"] for item in formal_instances}
    formal_rows = [row for row in rows if row["instance"] in formal_names]
    gate_rows = [row for row in rows if row["instance"] == "polska_S10.jcc"]
    gate_proved = [row for row in gate_rows if is_optimal(row) and finite(row.get("final_incumbent")) is not None]
    gate_values = [float(row["final_incumbent"]) for row in gate_proved]
    gate_relative_spread = ((max(gate_values) - min(gate_values)) / max(1.0, max(abs(v) for v in gate_values))
                            if len(gate_values) == 4 else None)
    gate_nontrivial = len(gate_rows) == 4 and all(
        finite(row.get("open_arcs_ratio")) is not None and float(row["open_arcs_ratio"]) < 1.0 - 1e-9
        for row in gate_rows)
    gate = {"passed": len(gate_proved) == 4 and gate_relative_spread is not None and
            gate_relative_spread <= 1e-3 and gate_nontrivial,
            "rows": gate_rows, "max_relative_objective_spread": gate_relative_spread,
            "all_open_arcs_ratio_below_one": gate_nontrivial}
    consistency = consistency_audit(formal_rows)
    formal_statuses = [str(row["final_status"]) for row in formal_rows]
    external_count = sum(status == "EXTERNAL_TIMEOUT" for status in formal_statuses)
    process_count = sum(status == "PROCESS_ERROR" for status in formal_statuses)

    network_groups = []
    for network in ("polska", "abilene", "nobel-us", "atlanta", "geant", "france"):
        instances = [item for item in formal_instances if item["network"] == network]
        names = {item["instance"] for item in instances}
        network_groups.append((network, [row for row in formal_rows if row["instance"] in names], instances))
    network_groups.append(("ALL", formal_rows, formal_instances))
    scenario_groups = []
    for scenario_count in (128, 256, 512):
        instances = [item for item in formal_instances if item["n_scenarios"] == scenario_count]
        names = {item["instance"] for item in instances}
        scenario_groups.append((f"S={scenario_count}", [row for row in formal_rows if row["instance"] in names], instances))
    scenario_groups.append(("ALL", formal_rows, formal_instances))

    pairwise = pairwise_wtl(formal_rows)
    summaries = {
        "benchmark": "SNDlib Batch 2",
        "solver_sha256": sha256_file(EXE),
        "run_progress": {"total_arms": 76,
                         "completed_arms": sum(valid_run(row) or row["final_status"] == "SKIPPED_DEF_SIZE_CAP" for row in rows),
                         "not_run_arms": sum(row["final_status"] == "NOT_RUN" for row in rows)},
        "polska_S10_gate": gate,
        "formal_correctness_audit": {
            **consistency, "external_timeout_count": external_count,
            "process_error_count": process_count,
        },
        "definitions": {
            "optimal": "status text contains 'integer optimal' (includes tolerance status)",
            "sgm_time": "exp(mean(log(min(time_s, 900)+1)))-1",
            "sgm_nodes": "exp(mean(log(nodes+10)))-10",
            "paired_sgm_speedup": "geometric mean((min(baseline_time,900)+1)/(min(PMQM_time,900)+1)); >1 favors PMQM",
            "gap_average": "mean over records with an incumbent; denominator reported in each method summary",
            "pairwise": "proof priority; both proven compare time (<5% or <0.1s tie); both unproven compare incumbent presence, then final gap (<0.5 percentage points tie)",
        },
        "table3b_by_network": {label: group_summary(group_rows, instances)
                               for label, group_rows, instances in network_groups},
        "table3c_by_scenarios": {label: group_summary(group_rows, instances)
                                 for label, group_rows, instances in scenario_groups},
        "pairwise_win_tie_loss": pairwise,
        "rows": rows,
    }
    summary_path = RESULTS / "batch2_summary_tables.json"
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(json.dumps(summaries, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(summary_path)

    report = [
        "# Batch 2: SNDlib real-backbone experiment report", "",
        f"- Formal instances: {len(formal_instances)}/18; all rows including `polska_S10` gate: {len(rows)}/76; completed: {summaries['run_progress']['completed_arms']}; pending: {summaries['run_progress']['not_run_arms']}.",
        f"- Solver SHA-256: `{summaries['solver_sha256']}`; 4 threads with P-core mask `0x55`; CPLEX wall limit 900 s; watchdog 945 s (decomposition) / 990 s (DEF).",
        "- Scenario protocol uses one `D_512` per network and nested prefixes for S=128/256/512; `polska_S10` uses the same prefix and kappa.",
        "- SGM Time uses shift 1 s; SGM Nodes uses shift 10; times are capped at 900 s. Speedup is the paired geometric mean of `(min(baseline,900)+1)/(min(PMQM,900)+1)`, so values >1 favor PMQM.",
        "- Average final gap reports its incumbent denominator. Optimal counts include integer optimal tolerance statuses.", "",
        "## Global correctness audit", "",
        "### `polska_S10` four-arm gate", "",
        f"- Gate passed: **{gate['passed']}**; max relative objective difference: {fmt(gate_relative_spread, 9)}; every optimal solution has open-arcs ratio <1: {gate_nontrivial}.",
        "", "|method|status|incumbent|open arcs ratio|time (s)|", "|---|---|---:|---:|---:|"]
    for row in gate_rows:
        report.append("|" + "|".join((LABELS[row["method"]], str(row["final_status"]),
            fmt(row.get("final_incumbent"), 6), fmt(row.get("open_arcs_ratio"), 6), fmt(row.get("total_time_s")))) + "|")
    report += ["", f"- Formal instances with >=2 proven objective values: {consistency['instances_with_two_or_more_proofs']}; all relative differences <=1e-3: **{consistency['all_consistent']}**; max relative difference: {fmt(consistency['max_relative_difference'], 9)}.",
               f"- Formal `EXTERNAL_TIMEOUT`: {external_count}; `PROCESS_ERROR`: {process_count}."]
    if consistency["exceptions"]:
        report += ["", "Objective exceptions:"]
        for item in consistency["exceptions"]:
            report.append(f"- `{item['instance']}` methods={item['methods']} objectives={item['incumbents']} relative difference={item['max_relative_difference']:.6g}.")

    report += ["", "## Table 3A: instance-level results", "",
               "|network|instance|method|root LP base|root LP final|time s|nodes|FlowMIS LPs|best bound|incumbent|gap %|open arcs %|status|",
               "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in formal_rows:
        open_ratio = finite(row.get("open_arcs_ratio"))
        report.append("|" + "|".join((row["network"], row["instance"], LABELS[row["method"]],
            fmt(row.get("root_lp_base")), fmt(row.get("root_lp_final")), fmt(row.get("total_time_s")),
            fmt(row.get("bc_nodes"), 0), fmt(row.get("flowmis_lp_calls"), 0),
            fmt(row.get("final_best_bound")), fmt(row.get("final_incumbent")),
            fmt(row.get("final_gap_pct")), fmt(100.0 * open_ratio) if open_ratio is not None else "—",
            str(row["final_status"]))) + "|")

    report += [""] + table_summary_lines("Table 3B: by network", network_groups)
    report += [""] + table_summary_lines("Table 3C: by scenario count", scenario_groups)
    report += ["", "## Pairwise Win / Tie / Loss", "",
               "A proven optimum beats an unproven result. If both prove, faster wins, with a tie at <5% relative time difference or <0.1 s. If neither proves, an incumbent beats no incumbent; with two incumbents, lower final gap wins, with a tie below 0.5 percentage points. DEF size-cap skips are excluded from that pair.",
               "", "|first method|second method|paired|first wins|ties|second wins|", "|---|---|---:|---:|---:|---:|"]
    for item in pairwise:
        report.append("|" + "|".join((LABELS[item["first"]], LABELS[item["second"]],
            str(item["paired"]), str(item["wins_first"]), str(item["ties"]), str(item["wins_second"]))) + "|")
    report += ["", "## SNDlib calibration and nested-export audit", "",
               "|network|V/A/K|rho base|rho max S512|kappa|peak after scaling|source SHA-256|", "|---|---|---:|---:|---:|---:|---|"]
    for name, item in manifest["networks"].items():
        report.append("|" + "|".join((name, f"{item['n_nodes']}/{item['n_arcs']}/{item['n_commodities']}",
            fmt(item["rho_base"], 6), fmt(item["rho_max_512"], 6), fmt(item["kappa"], 9),
            fmt(item["peak_utilization_after_scaling"], 6), item["native_sha256"])) + "|")
    report += ["", "All 19 exported JCC hashes and the SNDlib calibration provenance are recorded in `batch2_manifest.json`.", ""]
    (RESULTS / "BATCH2_SNDLIB_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {summary_path} and {RESULTS / 'BATCH2_SNDLIB_REPORT.md'}; "
          f"completed {summaries['run_progress']['completed_arms']}/76; gate={gate['passed']}")


if __name__ == "__main__":
    main()
