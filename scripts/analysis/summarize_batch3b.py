from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

import csv
import itertools
import json
import math
import statistics
import csv
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "results_batch3b"
AUDIT = RESULTS / "abilene_truth_audit.json"
TABLE5 = RESULTS / "table5_ablation_raw.csv"
TABLE6A = RESULTS / "table6a_scaling_pcores.csv"
SCALING = RESULTS / "fig2_scenario_scaling.csv"
SENS = RESULTS / "table6b_sensitivity_raw.csv"
FIGURE_DATA = RESULTS / "batch3b_figure_data.json"
METHODS = ("wouda24", "luedtke14_base", "pmqm_frozen")
METHOD_LABELS = {"wouda24": "Wouda24", "luedtke14_base": "FlowMIS+Mix",
                 "pmqm_frozen": "PMQM-B&C",
                 "par_mqm_full": "PMQM-B&C", "luedtke_raw": "FlowMIS+Mix",
                 "def": "CPLEX DEF", "def_benders": "CPLEX Auto-Benders"}
LIMIT = 900.0


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def fnum(value) -> float | None:
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def is_optimal(row: dict) -> bool:
    return "integer optimal" in str(row.get("final_status", "")).lower()


def valid_time(row: dict) -> bool:
    return str(row.get("final_status", "")) not in {
        "", "NOT_RUN", "PROCESS_ERROR", "NO_JSON", "SKIPPED_DEF_SIZE_CAP",
    }


def time_s(row: dict) -> float | None:
    if not valid_time(row):
        return None
    value = fnum(row.get("total_time_s"))
    return min(LIMIT, max(0.0, value if value is not None else LIMIT))


def time_s(row: dict) -> float | None:
    if not valid_time(row):
        return None
    value = fnum(row.get("total_time_s"))
    return min(LIMIT, max(0.0, value if value is not None else LIMIT))


def sgm(values: list[float], shift: float = 1.0) -> float | None:
    return math.exp(statistics.mean(math.log(max(0.0, value) + shift) for value in values)) - shift if values else None


def paired_sgm_speedup(rows: list[dict], base: str, proposed: str) -> tuple[float | None, int]:
    by_key = {(row.get("instance"), row.get("method")): row for row in rows}
    ratios = []
    for instance in sorted({row.get("instance") for row in rows}):
        a, b = by_key.get((instance, base)), by_key.get((instance, proposed))
        if a is None or b is None:
            continue
        ta, tb = time_s(a), time_s(b)
        if ta is not None and tb is not None:
            ratios.append((min(ta, LIMIT) + 1.0) / (min(tb, LIMIT) + 1.0))
    return (math.exp(statistics.mean(math.log(value) for value in ratios)) if ratios else None, len(ratios))


def paired_thread_speedup(rows: list[dict], base_threads: int, proposed_threads: int) -> tuple[float | None, int]:
    by_key = {(row.get("instance"), int(row.get("threads", 0))): row for row in rows}
    ratios = []
    for instance in sorted({row.get("instance") for row in rows}):
        base, proposed = by_key.get((instance, base_threads)), by_key.get((instance, proposed_threads))
        if base is None or proposed is None:
            continue
        tb, tp = time_s(base), time_s(proposed)
        if tb is not None and tp is not None:
            ratios.append((tb + 1.0) / (tp + 1.0))
    return (math.exp(statistics.mean(math.log(value) for value in ratios)) if ratios else None, len(ratios))


def summary_for(rows: list[dict], method: str, denominator: int | None = None) -> dict:
    selected = [row for row in rows if row.get("method") == method]
    times = [time_s(row) for row in selected if time_s(row) is not None]
    nodes = [value for row in selected if valid_time(row) and (value := fnum(row.get("bc_nodes"))) is not None]
    calls = [value for row in selected if valid_time(row) and (value := fnum(row.get("flowmis_lp_calls"))) is not None]
    gaps = [value for row in selected if valid_time(row) and (value := fnum(row.get("final_gap_pct"))) is not None]
    return {"method": method, "n_total": denominator if denominator is not None else len(selected),
            "n_runs": len(times), "n_optimal": sum(is_optimal(row) for row in selected),
            "n_with_incumbent": len(gaps), "sgm_time_s_shift1": sgm(times, 1.0),
            "sgm_nodes_shift10": sgm(nodes, 10.0),
            "avg_flowmis_lp_calls": statistics.mean(calls) if calls else None,
            "avg_final_gap_pct": statistics.mean(gaps) if gaps else None,
            "gap_denominator": len(gaps)}


def pair_verdict(a: dict, b: dict) -> str | None:
    if not valid_time(a) or not valid_time(b):
        return None
    oa, ob = is_optimal(a), is_optimal(b)
    if oa != ob:
        return "first" if oa else "second"
    if oa:
        ta, tb = time_s(a), time_s(b)
        if ta is None or tb is None:
            return "tie"
        diff = ta - tb
        if abs(diff) < 0.1 or abs(diff) / max(abs(ta), abs(tb), 1e-12) < 0.05:
            return "tie"
        return "first" if diff < 0 else "second"
    ia, ib = fnum(a.get("final_incumbent")) is not None, fnum(b.get("final_incumbent")) is not None
    if ia != ib:
        return "first" if ia else "second"
    if not ia:
        return "tie"
    ga, gb = fnum(a.get("final_gap_pct")), fnum(b.get("final_gap_pct"))
    if ga is None or gb is None or abs(ga - gb) < 0.5:
        return "tie"
    return "first" if ga < gb else "second"


def pairwise(rows: list[dict], methods: tuple[str, ...], key_field: str = "instance") -> list[dict]:
    by_key = {(row.get(key_field), row.get("method")): row for row in rows}
    keys = sorted({row.get(key_field) for row in rows})
    result = []
    for first, second in itertools.combinations(methods, 2):
        win1 = ties = win2 = 0
        for key in keys:
            a, b = by_key.get((key, first)), by_key.get((key, second))
            if a is None or b is None:
                continue
            verdict = pair_verdict(a, b)
            if verdict == "first": win1 += 1
            elif verdict == "second": win2 += 1
            elif verdict == "tie": ties += 1
        result.append({"first": first, "second": second, "paired": win1 + ties + win2,
                       "wins_first": win1, "ties": ties, "wins_second": win2})
    return result


def fmt(value, digits: int = 3) -> str:
    number = fnum(value)
    return "—" if number is None else f"{number:.{digits}f}"


def main() -> None:
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    table5 = read_csv(TABLE5)
    table5_levels = ("L0_Wouda24", "L1a_FlowMIS_Mix", "L1b_Plus_PrefixLift", "L2_Plus_MetricTrunc",
                     "L3_Plus_CondNode", "L4_PMQM_Frozen", "L5_Neg_RayPool")
    table5_comparison_rows = [{**row, "method": row["level"]} for row in table5]
    for row in table5:
        cache = RESULTS / "runs" / f"m1__{Path(row['instance']).stem}__{row['level']}.json"
        if cache.is_file():
            row["ray_pool_hits"] = json.loads(cache.read_text(encoding="utf-8"))["solver_result"].get("ray_pool_hits", 0)
        else:
            row["ray_pool_hits"] = ""
    if table5:
        columns = list(table5[0].keys())
        if "ray_pool_hits" not in columns:
            columns.append("ray_pool_hits")
        temporary_csv = TABLE5.with_name(TABLE5.name + ".tmp")
        with temporary_csv.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(table5)
        temporary_csv.replace(TABLE5)
    table6a = read_csv(TABLE6A)
    scaling = read_csv(SCALING)
    sensitivity = read_csv(SENS)
    robustness_rows = [row for row in sensitivity if row.get("study") == "4B_robustness"]
    figure_data = json.loads(FIGURE_DATA.read_text(encoding="utf-8")) if FIGURE_DATA.exists() else {}
    fig1_profile = figure_data.get("fig1_performance_profile", {})
    dense_def_supplement = fig1_profile.get("classic_def_dense_supplement", [])
    dense_def_unavailable = fig1_profile.get("classic_def_dense_unavailable", [])
    results = {
        "abilene_truth_audit": audit,
        "table5": {"rows": table5,
                   "methods": {level: summary_for(table5_comparison_rows, level, 8)
                               for level in table5_levels},
                   "avg_ray_pool_hits_by_level": {
                       level: statistics.mean([fnum(row.get("ray_pool_hits")) or 0.0
                                               for row in table5 if row["level"] == level])
                       for level in table5_levels},
                   "pairwise_levels": pairwise(table5_comparison_rows, table5_levels)},
        "table6a": {"rows": table6a, "by_threads": {
            str(t): {method: summary_for([r for r in table6a if int(r["threads"]) == t], method, 6)
                     for method in ("pmqm_frozen",)} for t in (1, 2, 4)},
            "speedups": {"1_to_2": paired_thread_speedup(table6a, 1, 2),
                         "1_to_4": paired_thread_speedup(table6a, 1, 4)} },
        "fig2_scenario_scaling": {"rows": scaling},
        "table6b": {"rows": sensitivity,
                    "pareto_rows": [row for row in sensitivity if row.get("study") == "4A_pareto"],
                    "robustness_rows": robustness_rows,
                    "robustness_pairwise_win_tie_loss": pairwise(robustness_rows, METHODS)},
        "figures": figure_data,
    }
    summary_path = RESULTS / "batch3b_summary_tables.json"
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(summary_path)

    report = [
        "# Batch 3B final report", "",
        f"- Step 0 Abilene truth audit passed: **{audit['ABILENE_DECOMP_VERIFIED_TRUE']}**.",
        f"- S128/S256 PMQM y/z solutions independently feasible in {sum(case['n_highs_solved'] for case in audit['cases'])} active scenarios; maximum tau `{max(case['max_tau_highs'] for case in audit['cases']):.3g}`, maximum primal residual `{max(case['max_primal_residual'] for case in audit['cases']):.3g}`.",
        f"- Current release binary SHA-256: `{audit['release_solver_sha256']}`.",
        f"- CPLEX Auto-Benders numerical emphasis diagnostic: `{audit['cplex_auto_benders_numerical_emphasis_diagnostic']['status']}`, incumbent `{fmt(audit['cplex_auto_benders_numerical_emphasis_diagnostic'].get('incumbent'))}` vs target 15047; match={audit['cplex_auto_benders_numerical_emphasis_diagnostic']['matches_target']}.", "",
        "## Table 5: component ablation", "",
        "|level|#Opt/8|SGM Time s|SGM Nodes|Avg FlowMIS LPs|Avg Gap %|", "|---|---:|---:|---:|---:|---:|"]
    levels = table5_levels
    for level in levels:
        item = summary_for(table5_comparison_rows, level, 8)
        report.append("|" + "|".join((level, f"{item['n_optimal']}/8", fmt(item['sgm_time_s_shift1']),
            fmt(item['sgm_nodes_shift10']), fmt(item['avg_flowmis_lp_calls']), fmt(item['avg_final_gap_pct']))) + "|")
    ray_hits = results["table5"]["avg_ray_pool_hits_by_level"]
    report += ["", f"Average global ray-pool hits per case: L4={fmt(ray_hits.get('L4_PMQM_Frozen'))}; L5={fmt(ray_hits.get('L5_Neg_RayPool'))}.", ""]
    report += ["", "### Component transitions", "",
               "Paired shifted-SGM speedup uses `(previous time+1)/(next time+1)`; positive node reduction means the next level uses fewer nodes.",
               "", "|transition|paired|median speedup|median node reduction %|median gap change pp|", "|---|---:|---:|---:|---:|"]
    transition_pairs = (("L0_Wouda24", "L1a_FlowMIS_Mix"),
                        ("L1a_FlowMIS_Mix", "L1b_Plus_PrefixLift"),
                        ("L1b_Plus_PrefixLift", "L2_Plus_MetricTrunc"),
                        ("L2_Plus_MetricTrunc", "L3_Plus_CondNode"),
                        ("L3_Plus_CondNode", "L4_PMQM_Frozen"),
                        ("L4_PMQM_Frozen", "L5_Neg_RayPool"))
    by_case_level = {(row["instance"], row["level"]): row for row in table5}
    transition_json = []
    for previous, next_level in transition_pairs:
        speed = []; node_reductions = []; gap_changes = []
        for case in sorted({row["instance"] for row in table5}):
            a, b = by_case_level[(case, previous)], by_case_level[(case, next_level)]
            ta, tb = time_s(a), time_s(b)
            if ta is not None and tb is not None:
                speed.append((ta + 1.0) / (tb + 1.0))
            na, nb = fnum(a.get("bc_nodes")), fnum(b.get("bc_nodes"))
            if na is not None and nb is not None:
                node_reductions.append(100.0 * (na - nb) / max(1.0, na))
            ga, gb = fnum(a.get("final_gap_pct")), fnum(b.get("final_gap_pct"))
            if ga is not None and gb is not None:
                gap_changes.append(gb - ga)
        entry = {"previous": previous, "next": next_level, "paired": len(speed),
                 "median_shifted_speedup": statistics.median(speed) if speed else None,
                 "median_node_reduction_pct": statistics.median(node_reductions) if node_reductions else None,
                 "median_gap_change_pp": statistics.median(gap_changes) if gap_changes else None}
        transition_json.append(entry)
        report.append("|" + "|".join((f"{previous} → {next_level}", str(entry['paired']),
            fmt(entry['median_shifted_speedup']), fmt(entry['median_node_reduction_pct']),
            fmt(entry['median_gap_change_pp']))) + "|")
    results["table5"]["transitions"] = transition_json

    report += ["", "## Table 6A: 1/2/4 P-core scaling", "",
               "|instance|1T s|2T s|4T s|1→2 speedup|1→4 speedup|1T gap|2T gap|4T gap|", "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    t6by = {(row['instance'], int(row['threads'])): row for row in table6a}
    for instance in sorted({row['instance'] for row in table6a}):
        a, b, c = (t6by[(instance, t)] for t in (1, 2, 4))
        t1, t2, t4 = (time_s(row) for row in (a, b, c))
        report.append("|" + "|".join((instance, fmt(t1), fmt(t2), fmt(t4),
            fmt((t1 + 1.0) / (t2 + 1.0)) if t1 is not None and t2 is not None else "—",
            fmt((t1 + 1.0) / (t4 + 1.0)) if t1 is not None and t4 is not None else "—",
            fmt(a.get('final_gap_pct')), fmt(b.get('final_gap_pct')), fmt(c.get('final_gap_pct')))) + "|")
    france = [row for row in table6a if row['instance'] == 'france_S256.jcc']
    if france:
        report += ["", "France S256 nodes/sec by thread count: " + ", ".join(
            f"{row['threads']}T={fmt((fnum(row.get('bc_nodes')) or 0.0)/(fnum(row.get('bc_time_s')) or 1.0))}"
            for row in sorted(france, key=lambda value: int(value['threads']))) + ".", ""]

    report += ["## Figure 2 data: scenario scaling", "",
               "|network|S|method|status|time s|gap %|", "|---|---:|---|---|---:|---:|"]
    for row in scaling:
        report.append("|" + "|".join((row['network'], str(row['n_scenarios']), METHOD_LABELS.get(row['method'], row['method']),
            str(row['final_status']), fmt(row.get('total_time_s')), fmt(row.get('final_gap_pct')))) + "|")

    report += ["", "## Table 6B: alpha/rho sensitivity", "",
               "|study|network|alpha|rho|method|status|incumbent|gap %|open arcs %|", "|---|---|---:|---:|---|---|---:|---:|---:|"]
    for row in sensitivity:
        op = fnum(row.get('open_arcs_ratio'))
        report.append("|" + "|".join((row.get('study', ''), row.get('network', ''), fmt(row.get('alpha'), 2),
            fmt(row.get('rho'), 1), METHOD_LABELS.get(row.get('method_id', row.get('method', '')), row.get('method', '')),
            str(row.get('final_status', '')), fmt(row.get('final_incumbent')), fmt(row.get('final_gap_pct')),
            fmt(op * 100) if op is not None else "—")) + "|")
    report += ["", "### Table 6B robustness pairwise wins/ties/losses", "",
               "|first method|second method|paired parameter points|first wins|ties|second wins|",
               "|---|---|---:|---:|---:|---:|"]
    for item in results["table6b"]["robustness_pairwise_win_tie_loss"]:
        report.append("|" + "|".join((METHOD_LABELS[item["first"]], METHOD_LABELS[item["second"]],
            str(item["paired"]), str(item["wins_first"]), str(item["ties"]), str(item["wins_second"]))) + "|")

    report += ["", "## Figures", "",
               "The figure script produces 300-DPI PNG and vector PDF outputs for Figures 1–3.", "",
               "- `fig1_performance_profile.pdf/.png`: 80 cases on the left; 41 DEF-eligible cases on the right.",
               f"- Figure 1(b) retains all 41 instances in its denominator. Classic DEF dense supplement: {len(dense_def_supplement)}/4 arms recorded; still unavailable: {len(dense_def_unavailable)}. The two Auto-Benders/Abilene objective inconsistencies are excluded from certified solves.",
               "- `fig2_scenario_scaling.pdf/.png`: R07, R10, Abilene, Nobel-us across S=128–2000.",
               "- `fig3_pareto_reliability_cost.pdf/.png`: Polska, Abilene, Nobel-us reliability/cost frontiers.", "",
               "## Abilene Auto-Benders note", "",
               "HiGHS validates the PMQM y/z designs for all active Abilene S128/S256 scenarios. The numerical-emphasis Auto-Benders diagnostic did not recover the PMQM objectives. The two Auto-Benders objective mismatches are listed in the Step 0 JSON audit and must remain disclosed in the paper.", ""]
    (RESULTS / "BATCH3B_FINAL_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    # Write transitions added after the initial JSON structure was prepared.
    temporary = (RESULTS / "batch3b_summary_tables.json").with_name("batch3b_summary_tables.json.tmp")
    temporary.write_text(json.dumps(results, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(RESULTS / "batch3b_summary_tables.json")
    print(f"Wrote {RESULTS / 'BATCH3B_FINAL_REPORT.md'} and batch3b_summary_tables.json")


if __name__ == "__main__":
    main()
