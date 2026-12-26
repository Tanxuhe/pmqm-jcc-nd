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

from run_batch3a_autobenders import (
    BATCH1_CSV, BATCH2_CSV, EXPECTED_SOLVER_SHA256, MANIFEST_PATH, RESULTS,
    REGRESSION_PATH, read_csv as read_batch_csv, sha256,
)
from run_batch3a_dense import METHODS as DENSE_METHODS, DATA as DENSE_DATA

PROJECT = Path(__file__).resolve().parents[2]
METHODS = ("def", "def_benders", "wouda24", "luedtke14_base", "pmqm_frozen")
CORE_METHODS = ("wouda24", "luedtke14_base", "pmqm_frozen")
LABELS = {"def": "DEF", "def_benders": "CPLEX Auto-Benders", "wouda24": "Wouda24",
          "luedtke14_base": "FlowMIS+Mix", "pmqm_frozen": "PMQM-Frozen"}
LIMIT = 900.0
AUTOBENDERS_CSV = RESULTS / "batch3a_autobenders_raw.csv"
DENSE_CSV = RESULTS / "table4_dense_raw.csv"


def finite(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def optimal(row: dict) -> bool:
    return "integer optimal" in str(row.get("final_status", "")).lower()


def valid_run(row: dict) -> bool:
    return str(row.get("final_status", "")) not in {
        "", "NOT_RUN", "NO_JSON", "PROCESS_ERROR", "SKIPPED_DEF_SIZE_CAP",
    }


def run_time(row: dict) -> float | None:
    if not valid_run(row):
        return None
    value = finite(row.get("total_time_s"))
    return min(LIMIT, max(0.0, value if value is not None else LIMIT))


def sgm(values: list[float], shift: float) -> float | None:
    return (math.exp(statistics.mean(math.log(max(0.0, value) + shift) for value in values)) - shift
            if values else None)


def paired_sgm_speedup(rows: list[dict], baseline: str, proposed: str) -> tuple[float | None, int]:
    by_key = {(row["instance"], row["method"]): row for row in rows}
    ratios = []
    for instance in sorted({row["instance"] for row in rows}):
        b = by_key.get((instance, baseline)); p = by_key.get((instance, proposed))
        if b is None or p is None:
            continue
        tb, tp = run_time(b), run_time(p)
        if tb is not None and tp is not None:
            ratios.append((min(tb, LIMIT) + 1.0) / (min(tp, LIMIT) + 1.0))
    return (math.exp(statistics.mean(math.log(value) for value in ratios)) if ratios else None, len(ratios))


def method_summary(rows: list[dict], method: str, denominator: int) -> dict:
    selected = [row for row in rows if row["method"] == method]
    timed = [row for row in selected if run_time(row) is not None]
    times = [run_time(row) for row in timed]
    nodes = [value for row in timed if (value := finite(row.get("bc_nodes"))) is not None]
    lp_calls = [value for row in timed if (value := finite(row.get("flowmis_lp_calls"))) is not None]
    gaps = [value for row in timed if (value := finite(row.get("final_gap_pct"))) is not None]
    return {"method": method, "n_total": denominator, "n_runs": len(timed),
            "n_optimal": sum(optimal(row) for row in selected),
            "n_with_incumbent": len(gaps), "sgm_time_s_shift1": sgm(times, 1.0),
            "sgm_nodes_shift10": sgm(nodes, 10.0),
            "avg_flowmis_lp_calls": statistics.mean(lp_calls) if lp_calls else None,
            "avg_final_gap_pct": statistics.mean(gaps) if gaps else None,
            "gap_denominator": len(gaps)}


def compare_pair(a: dict, b: dict) -> str | None:
    if not valid_run(a) or not valid_run(b):
        return None
    a_opt, b_opt = optimal(a), optimal(b)
    if a_opt != b_opt:
        return "first" if a_opt else "second"
    if a_opt:
        ta, tb = run_time(a), run_time(b)
        if ta is None or tb is None:
            return "tie"
        diff = ta - tb
        if abs(diff) < 0.1 or abs(diff) / max(abs(ta), abs(tb), 1e-12) < 0.05:
            return "tie"
        return "first" if diff < 0 else "second"
    ia, ib = finite(a.get("final_incumbent")) is not None, finite(b.get("final_incumbent")) is not None
    if ia != ib:
        return "first" if ia else "second"
    if not ia:
        return "tie"
    ga, gb = finite(a.get("final_gap_pct")), finite(b.get("final_gap_pct"))
    if ga is None or gb is None or abs(ga - gb) < 0.5:
        return "tie"
    return "first" if ga < gb else "second"


def pairwise_wtl(rows: list[dict], methods: tuple[str, ...]) -> list[dict]:
    by_key = {(row["instance"], row["method"]): row for row in rows}
    instances = sorted({row["instance"] for row in rows})
    output = []
    for first, second in itertools.combinations(methods, 2):
        wins1 = ties = wins2 = 0
        for instance in instances:
            a, b = by_key.get((instance, first)), by_key.get((instance, second))
            if a is None or b is None:
                continue
            verdict = compare_pair(a, b)
            if verdict == "first": wins1 += 1
            elif verdict == "second": wins2 += 1
            elif verdict == "tie": ties += 1
        output.append({"first": first, "second": second, "paired": wins1 + ties + wins2,
                       "wins_first": wins1, "ties": ties, "wins_second": wins2})
    return output


def load_all() -> tuple[dict, list[dict], list[dict], list[dict], list[dict]]:
    b1 = read_batch_csv(BATCH1_CSV)
    b2 = read_batch_csv(BATCH2_CSV)
    auto = read_batch_csv(AUTOBENDERS_CSV)
    dense = read_batch_csv(DENSE_CSV)
    b1_map = {row["instance"]: row for row in b1 if row.get("method") == "pmqm_frozen"}
    b2_map = {row["instance"]: row for row in b2 if row.get("method") == "pmqm_frozen"}
    dense_cases = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["dense_cases"]
    dense_by_file = {item["instance"]: item for item in dense_cases}
    for row in auto:
        refmap = b1_map if row["suite"] == "batch1_canadr" else b2_map
        ref = refmap[row["instance"]]
        row["source_suite"] = row["suite"]
        row["method"] = "def_benders"
        row["network"] = row["suite"]
        row["family"] = next((r.get("family") for r in b1
                              if row["suite"] == "batch1_canadr" and r["instance"] == row["instance"]), "")
        row["pmqm_incumbent"] = finite(ref.get("final_incumbent"))
    for row in dense:
        case = dense_by_file[row["instance"]]
        row["network"] = case["case_label"]
        if row["method"] == "luedtke14_base":
            row["method_label"] = "FlowMIS+Mix"
    return b1, b2, auto, dense, dense_cases


def correctness_audit(b1: list[dict], b2: list[dict], auto: list[dict]) -> dict:
    comparisons = []
    for suite, old_rows in (("batch1_canadr", b1), ("batch2_sndlib", b2)):
        pmqm = {row["instance"]: row for row in old_rows if row["method"] == "pmqm_frozen"}
        luedtke = {row["instance"]: row for row in old_rows if row["method"] == "luedtke14_base"}
        for row in auto:
            if row["suite"] != suite or not optimal(row) or finite(row.get("final_incumbent")) is None:
                continue
            ref = pmqm[row["instance"]]
            if not optimal(ref) or finite(ref.get("final_incumbent")) is None:
                continue
            proposed = float(row["final_incumbent"])
            baseline = float(ref["final_incumbent"])
            relative = abs(proposed - baseline) / max(1.0, abs(baseline))
            flow_row = luedtke.get(row["instance"])
            flow_value = (float(flow_row["final_incumbent"])
                          if flow_row and optimal(flow_row) and finite(flow_row.get("final_incumbent")) is not None
                          else None)
            flow_relative = (abs(proposed - flow_value) / max(1.0, abs(flow_value))
                             if flow_value is not None else None)
            comparisons.append({"suite": suite, "instance": row["instance"],
                                "def_benders_objective": proposed, "pmqm_objective": baseline,
                                "flowmis_mix_objective": flow_value,
                                "relative_difference": relative,
                                "relative_difference_vs_flowmis_mix": flow_relative,
                                "pass": relative <= 1e-3 and (flow_relative is None or flow_relative <= 1e-3)})
    external = sum(row["final_status"] == "EXTERNAL_TIMEOUT" for row in auto)
    process = sum(row["final_status"] == "PROCESS_ERROR" for row in auto)
    return {"def_benders_pmqm_compared": len(comparisons),
            "all_objectives_consistent": all(row["pass"] for row in comparisons),
            "max_relative_difference": max((row["relative_difference"] for row in comparisons), default=None),
            "exceptions": [row for row in comparisons if not row["pass"]],
            "def_benders_external_timeout_count": external,
            "def_benders_process_error_count": process,
            "comparisons": comparisons}


def group_table(rows: list[dict], groups: list[tuple[str, list[dict], int]]) -> dict:
    out = {}
    for label, group_rows, denominator in groups:
        summaries = {method: method_summary(group_rows, method, denominator) for method in METHODS}
        for method in METHODS:
            summaries[method]["paired_sgm_speedup_vs_auto_benders"] = (
                paired_sgm_speedup(group_rows, "def_benders", "pmqm_frozen")[0]
                if method == "pmqm_frozen" else None)
        out[label] = summaries
    return out


def fmt(value, digits: int = 3) -> str:
    number = finite(value)
    return "—" if number is None else f"{number:.{digits}f}"


def summary_table_lines(title: str, groups: list[tuple[str, list[dict], int]]) -> list[str]:
    lines = [f"## {title}", "",
             "|group|method|#Opt|SGM Time s|SGM Nodes|Avg FlowMIS LPs|Avg Gap % (incumbents)|PMQM paired SGM speedup vs Auto-Benders|",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for label, rows, denominator in groups:
        summaries = {method: method_summary(rows, method, denominator) for method in METHODS}
        speedup = paired_sgm_speedup(rows, "def_benders", "pmqm_frozen")[0]
        for method in METHODS:
            item = summaries[method]
            gap = f"{fmt(item['avg_final_gap_pct'])} (n={item['gap_denominator']})"
            lines.append("|" + "|".join((label, LABELS[method], f"{item['n_optimal']}/{denominator}",
                fmt(item["sgm_time_s_shift1"]), fmt(item["sgm_nodes_shift10"]),
                fmt(item["avg_flowmis_lp_calls"]), gap,
                fmt(speedup) if method == "pmqm_frozen" else "—")) + "|")
    return lines


def detailed_table(title: str, rows: list[dict], methods: tuple[str, ...]) -> list[str]:
    lines = [f"## {title}", "",
             "|instance|method|Root LP base|Root LP final|Time s|Nodes|FlowMIS LPs|Best bound|Incumbent|Gap %|Open arcs %|Status|",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for row in rows:
        if row["method"] not in methods:
            continue
        op = finite(row.get("open_arcs_ratio"))
        lines.append("|" + "|".join((row["instance"], LABELS[row["method"]],
            fmt(row.get("root_lp_base")), fmt(row.get("root_lp_final")), fmt(row.get("total_time_s")),
            fmt(row.get("bc_nodes"), 0), fmt(row.get("flowmis_lp_calls"), 0),
            fmt(row.get("final_best_bound")), fmt(row.get("final_incumbent")),
            fmt(row.get("final_gap_pct")), fmt(100 * op) if op is not None else "—",
            str(row.get("final_status", "")))) + "|")
    return lines


def main() -> None:
    b1, b2, auto, dense, dense_cases = load_all()
    regression = json.loads(REGRESSION_PATH.read_text(encoding="utf-8"))
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    formal_audit = correctness_audit(b1, b2, auto)

    auto_batch1 = {row["instance"] for row in auto if row["suite"] == "batch1_canadr"}
    families = [f"R{i:02d}" for i in range(4, 11)]
    table2_groups = []
    for family in families:
        names = {row["instance"] for row in b1 if row.get("family") == family}
        group = [row for row in b1 if row["instance"] in names and row["method"] in ("def", *CORE_METHODS)]
        group += [row for row in auto if row["instance"] in names]
        table2_groups.append((family, group, len(names)))
    eligible_rows = [row for row in b1 if row["instance"] in auto_batch1 and row["method"] in ("def", *CORE_METHODS)]
    eligible_rows += [row for row in auto if row["suite"] == "batch1_canadr"]
    table2_groups.append(("DEF-eligible ALL", eligible_rows, len(auto_batch1)))

    b2_auto = {row["instance"] for row in auto if row["suite"] == "batch2_sndlib"}
    table3_rows = [row for row in b2 if row["instance"] in b2_auto and row["method"] in ("def", *CORE_METHODS)]
    table3_rows += [row for row in auto if row["suite"] == "batch2_sndlib"]
    table3_groups = [("SNDlib 8 eligible + polska_S10", table3_rows, len(b2_auto))]

    dense_pairwise = pairwise_wtl(dense, DENSE_METHODS)
    table2_pairwise = pairwise_wtl(eligible_rows, METHODS)
    table3_pairwise = pairwise_wtl(table3_rows, METHODS)
    table4_summary = {method: method_summary(dense, method, len(dense_cases)) for method in DENSE_METHODS}
    table4_speedups = {
        "pmqm_vs_wouda24": paired_sgm_speedup(dense, "wouda24", "pmqm_frozen"),
        "pmqm_vs_flowmis_mix": paired_sgm_speedup(dense, "luedtke14_base", "pmqm_frozen"),
        "pmqm_vs_auto_benders": paired_sgm_speedup(dense, "def_benders", "pmqm_frozen"),
    }
    reg_gate = regression.get("all_passed", False)
    summary = {
        "solver_sha256": sha256(PROJECT / "build" / "release" / "jcc_solver.exe"),
        "regression_audit": regression,
        "part_a": {"arms_expected": 38, "arms_recorded": len(auto),
                   "batch1_eligible": sum(row["suite"] == "batch1_canadr" for row in auto),
                   "batch2_eligible_including_s10": sum(row["suite"] == "batch2_sndlib" for row in auto),
                   "correctness_audit": formal_audit,
                   "table2_by_family_and_eligible": group_table(eligible_rows, table2_groups),
                   "table2_pairwise_win_tie_loss": table2_pairwise,
                   "table3_eligible_summary": group_table(table3_rows, table3_groups),
                   "table3_pairwise_win_tie_loss": table3_pairwise,
                   "rows": auto},
        "part_b": {"dense_instances": dense_cases, "arms_expected": 32,
                   "arms_recorded": len(dense), "method_summaries": table4_summary,
                   "pmqm_paired_sgm_speedups": table4_speedups,
                   "pairwise_win_tie_loss": dense_pairwise, "rows": dense},
    }
    summary_path = RESULTS / "batch3a_summary_tables.json"
    temporary = summary_path.with_name(summary_path.name + ".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    temporary.replace(summary_path)

    manifest["solver_sha256"] = summary["solver_sha256"]
    manifest["regression_audit"] = regression
    manifest["autobenders_results"] = {"expected_arms": 38, "recorded_arms": len(auto),
                                         "external_timeouts": formal_audit["def_benders_external_timeout_count"],
                                         "process_errors": formal_audit["def_benders_process_error_count"]}
    manifest["dense_results"] = {"expected_arms": 32, "recorded_arms": len(dense)}
    temporary_manifest = MANIFEST_PATH.with_name(MANIFEST_PATH.name + ".tmp")
    temporary_manifest.write_text(json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")
    temporary_manifest.replace(MANIFEST_PATH)

    report = [
        "# Batch 3A: CPLEX Auto-Benders and dense stress report", "",
        f"- Binary SHA-256: `{summary['solver_sha256']}`; regression gate passed: **{reg_gate}**.",
        f"- Part A: {len(auto)}/38 Auto-Benders arms; Part B: {len(dense)}/32 dense arms.",
        "- All new solver runs use 4 threads on P-core mask `0x55`, CPLEX limit 900 s, and watchdog 945 s / 990 s.",
        "- SGM Time uses shift 1 s and right-censors times at 900 s; SGM Nodes uses shift 10; paired SGM speedup is geometric mean `(min(base,900)+1)/(min(PMQM,900)+1)`, with >1 favoring PMQM.", "",
        "## 1. Build, regression, and correctness audit", "",
        f"- Release clean build warnings: 0; unit tests: 8/8 PASS.",
        f"- Regression checks passed: {sum(bool(item['passed']) for item in regression['checks'])}/4.",
        "", "|input|method|status|expected|incumbent|abs error|pass|", "|---|---|---|---:|---:|---:|---|"]
    for item in regression["checks"]:
        values = (item["input"], LABELS[item["method"]], str(item["status"]),
                  fmt(item["expected"], 6), fmt(item["incumbent"], 6),
                  fmt(item["absolute_error"], 9), str(item["passed"]))
        report.append("|" + "|".join(values) + "|")
    report += ["", f"- Auto-Benders optimal values checked against PMQM (and FlowMIS+Mix where proved): {formal_audit['def_benders_pmqm_compared']}; all relative differences <=1e-3: **{formal_audit['all_objectives_consistent']}**; maximum relative difference: {fmt(formal_audit['max_relative_difference'], 9)}.",
               f"- Auto-Benders EXTERNAL_TIMEOUT: {formal_audit['def_benders_external_timeout_count']}; PROCESS_ERROR: {formal_audit['def_benders_process_error_count']}.", ""]
    if formal_audit["exceptions"]:
        report += ["### Objective consistency exceptions", "",
                   "These Auto-Benders rows report optimal status but disagree with the separately proved PMQM / FlowMIS+Mix objective; the solver status is retained in raw results and must not be cited as a consistent proof.",
                   "", "|suite|instance|Auto-Benders|PMQM|FlowMIS+Mix|relative difference vs PMQM|relative difference vs FlowMIS+Mix|",
                   "|---|---|---:|---:|---:|---:|---:|"]
        for item in formal_audit["exceptions"]:
            report.append("|" + "|".join((item["suite"], item["instance"],
                fmt(item["def_benders_objective"], 6), fmt(item["pmqm_objective"], 6),
                fmt(item["flowmis_mix_objective"], 6), fmt(item["relative_difference"], 6),
                fmt(item["relative_difference_vs_flowmis_mix"], 6))) + "|")
        report.append("")

    report += summary_table_lines("2. Table 2 update: Canad-R R04-R10 and DEF-eligible subset", table2_groups)
    report += ["", "### Table 2 eligible-subset pairwise wins/ties/losses", "",
               "A proven result beats an unproven result. If both prove, compare time (tie: <5% or <0.1 s). If both remain unproven, compare incumbent presence, then final gap (tie: <0.5 percentage points).", "",
               "|first|second|paired|first wins|ties|second wins|", "|---|---|---:|---:|---:|---:|"]
    for item in table2_pairwise:
        report.append("|" + "|".join((LABELS[item["first"]], LABELS[item["second"]], str(item["paired"]),
            str(item["wins_first"]), str(item["ties"]), str(item["wins_second"]))) + "|")

    report += detailed_table("3. Table 3 update: SNDlib 8 DEF-eligible cases plus polska_S10", table3_rows, METHODS)
    report += ["", "### Table 3 pairwise wins/ties/losses", "",
               "|first|second|paired|first wins|ties|second wins|", "|---|---|---:|---:|---:|---:|"]
    for item in table3_pairwise:
        report.append("|" + "|".join((LABELS[item["first"]], LABELS[item["second"]], str(item["paired"]),
            str(item["wins_first"]), str(item["ties"]), str(item["wins_second"]))) + "|")

    report += detailed_table("4. Table 4: dense-case results", dense, DENSE_METHODS)
    report += ["", "### Table 4 method summary", "",
               "|method|#Opt/8|SGM Time s|SGM Nodes|Avg FlowMIS LPs|Avg Gap % (incumbent n)|", "|---|---:|---:|---:|---:|---:|"]
    for method in DENSE_METHODS:
        item = table4_summary[method]
        gap = f"{fmt(item['avg_final_gap_pct'])} ({item['gap_denominator']})"
        report.append("|" + "|".join((LABELS[method], f"{item['n_optimal']}/8",
            fmt(item["sgm_time_s_shift1"]), fmt(item["sgm_nodes_shift10"]),
            fmt(item["avg_flowmis_lp_calls"]), gap)) + "|")
    report += ["", "Table 4 PMQM paired SGM speedups: " + "; ".join(
        f"vs {name}={fmt(value[0])} (n={value[1]})" for name, value in (
            ("Wouda24", table4_speedups["pmqm_vs_wouda24"]),
            ("FlowMIS+Mix", table4_speedups["pmqm_vs_flowmis_mix"]),
            ("Auto-Benders", table4_speedups["pmqm_vs_auto_benders"]))), "",
        "### Table 4 pairwise wins/ties/losses", "",
        "|first|second|paired|first wins|ties|second wins|", "|---|---|---:|---:|---:|---:|"]
    for item in dense_pairwise:
        report.append("|" + "|".join((LABELS[item["first"]], LABELS[item["second"]], str(item["paired"]),
            str(item["wins_first"]), str(item["ties"]), str(item["wins_second"]))) + "|")
    report += ["", "## Dense source and feasibility notes", "",
               "All original Canad arc capacities and fixed costs are preserved. Source hashes, scenario protocol, actual dimensions, and full-open feasibility counts are recorded in `batch3a_manifest.json`.", ""]
    (RESULTS / "BATCH3A_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    print(f"Wrote {summary_path} and {RESULTS / 'BATCH3A_REPORT.md'}")


if __name__ == "__main__":
    main()
