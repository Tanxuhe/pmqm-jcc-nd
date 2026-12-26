from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "results_batch3b"
FIGURES = RESULTS / "figures"
M1 = PROJECT / "results_batch1_canadr" / "batch1_raw_results.csv"
M2 = PROJECT / "results_batch2_sndlib" / "batch2_raw_results.csv"
M3 = PROJECT / "results_batch3a" / "table4_dense_raw.csv"
SCALE = RESULTS / "fig2_scenario_scaling.csv"
SENS = RESULTS / "table6b_sensitivity_raw.csv"
AUDIT = RESULTS / "abilene_truth_audit.json"
LIMIT = 900.0
METHOD_LABELS = {"def": "CPLEX DEF", "def_benders": "CPLEX Auto-Benders",
                 "wouda24": "Wouda24", "luedtke14_base": "FlowMIS+Mix",
                 "pmqm_frozen": "PMQM-B&C"}
COLORS = {"def": "#555555", "def_benders": "#CC79A7", "wouda24": "#0072B2",
          "luedtke14_base": "#E69F00", "pmqm_frozen": "#009E73"}
MARKERS = {"def": "X", "def_benders": "D", "wouda24": "o", "luedtke14_base": "s", "pmqm_frozen": "^"}


def read_csv(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def number(value, default=None):
    try:
        result = float(value)
        return result if math.isfinite(result) else default
    except (TypeError, ValueError):
        return default


def proven(row: dict) -> bool:
    return "integer optimal" in str(row.get("final_status", "")).lower()


def limit_time(row: dict) -> float:
    value = number(row.get("total_time_s"), LIMIT)
    status = str(row.get("final_status", ""))
    if status == "NOT_RUN" or status == "SKIPPED_DEF_SIZE_CAP":
        return LIMIT
    return min(LIMIT, max(0.0, value))


def standard_record(row: dict, instance: str | None = None, method: str | None = None) -> dict:
    return {"instance": instance or row.get("instance", ""),
            "method": method or row.get("method", ""),
            "total_time_s": row.get("total_time_s"),
            "final_status": row.get("final_status", "NOT_RUN"),
            "final_incumbent": row.get("final_incumbent"),
            "final_gap_pct": row.get("final_gap_pct")}


def profile_points(records: list[dict], methods: list[str]) -> dict[str, list[float]]:
    instances = sorted({row["instance"] for row in records})
    by_key = {(row["instance"], row["method"]): row for row in records}
    ratios = {method: [] for method in methods}
    for instance in instances:
        available = [row for method in methods
                     if (row := by_key.get((instance, method))) is not None and proven(row)]
        if not available:
            for method in methods:
                ratios[method].append(float("inf"))
            continue
        best = min(limit_time(row) for row in available)
        for method in methods:
            row = by_key.get((instance, method))
            ratios[method].append(limit_time(row) / best if row is not None and proven(row) else float("inf"))
    tau = np.logspace(0.0, 2.0, 120)
    curves = {method: [sum(ratio <= point for ratio in ratios[method]) / max(1, len(instances))
                       for point in tau] for method in methods}
    return {"tau": tau.tolist(), "curves": curves, "n_instances": len(instances),
            "ratios": ratios}


def fig1_performance_profile() -> dict:
    batch1 = read_csv(M1)
    batch2 = [row for row in read_csv(M2) if row["instance"] != "polska_S10.jcc"]
    dense = read_csv(M3)
    audit = json.loads(AUDIT.read_text(encoding="utf-8"))
    bad_benders = {entry["instance"] for entry in audit.get("cases", []) if not entry.get("passed")}
    left_methods = ["wouda24", "luedtke14_base", "pmqm_frozen"]
    left_records = [standard_record(row) for row in batch1 + batch2 + dense
                    if row.get("method") in left_methods]

    b1_names = {row["instance"] for row in batch1 if row.get("method") == "def" and
                row.get("final_status") != "SKIPPED_DEF_SIZE_CAP"}
    b2_names = {row["instance"] for row in batch2 if row.get("method") == "def" and
                row.get("final_status") != "SKIPPED_DEF_SIZE_CAP"}
    dense_names = {row["instance"] for row in dense if row.get("method") == "def_benders" and
                   row.get("final_status") != "SKIPPED_DEF_SIZE_CAP"}
    eligible = b1_names | b2_names | dense_names
    right_methods = ["def", "def_benders", *left_methods]
    right_records = []
    for row in batch1 + batch2:
        if row.get("instance") in eligible and row.get("method") in ("def", *left_methods):
            right_records.append(standard_record(row))
    # B1/B2 Auto-Benders results are appended from the Batch 3A raw file.
    auto = read_csv(RESULTS.parent / "results_batch3a" / "batch3a_autobenders_raw.csv")
    for row in auto:
        if row.get("instance") in eligible:
            copied = standard_record(row, method="def_benders")
            if row.get("instance") in bad_benders and str(row.get("suite", "")).startswith("batch2"):
                copied["final_status"] = "unverified optimality mismatch"
            right_records.append(copied)
    for row in dense:
        if row.get("instance") in eligible and row.get("method") in ("wouda24", "luedtke14_base", "pmqm_frozen", "def_benders"):
            right_records.append(standard_record(row))
    dense_def_path = RESULTS / "fig1_dense_def_supplement.csv"
    dense_def = read_csv(dense_def_path) if dense_def_path.exists() else []
    dense_def_by_instance = {row["instance"]: row for row in dense_def}
    for instance in dense_names:
        supplemental = dense_def_by_instance.get(instance)
        if supplemental is not None:
            right_records.append(standard_record(supplemental, method="def"))
        else:
            right_records.append({"instance": instance, "method": "def", "total_time_s": 900.0,
                                  "final_status": "not run", "final_incumbent": None})

    left_profile = profile_points(left_records, left_methods)
    right_profile = profile_points(right_records, right_methods)
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.35), sharey=True)
    for ax, profile, methods, title, tag in (
        (axes[0], left_profile, left_methods, "80 formal instances", "(a)"),
        (axes[1], right_profile, right_methods, "41 DEF-eligible instances", "(b)"),
    ):
        tau = np.asarray(profile["tau"])
        for method in methods:
            ax.plot(tau, profile["curves"][method], label=METHOD_LABELS[method],
                    color=COLORS[method], marker=MARKERS[method], markevery=18,
                    linewidth=1.65, markersize=4.0)
        ax.set_xscale("log")
        ax.set_xlim(1, 100)
        ax.set_ylim(0, 1.02)
        ax.set_xlabel(r"performance ratio $\tau$")
        ax.set_title(f"{tag} {title}", fontsize=9)
        ax.grid(True, which="both", alpha=0.22, linewidth=0.5)
    axes[0].set_ylabel("fraction certified within $\\tau t_{min}$")
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.07), fontsize=7.3)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig1_performance_profile.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig1_performance_profile.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"left": left_profile, "right": right_profile,
            "classic_def_dense_unavailable": sorted(dense_names - set(dense_def_by_instance)),
            "classic_def_dense_supplement": dense_def,
            "benders_objective_mismatch_instances": sorted(bad_benders)}


def fig2_scenario_scaling() -> dict:
    rows = read_csv(SCALE)
    nets = [("r07.7", "Canad-R r07.7"), ("r10.7", "Canad-R r10.7"),
            ("abilene", "Abilene"), ("nobel-us", "Nobel-us")]
    methods = ["wouda24", "luedtke14_base", "pmqm_frozen"]
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 5.3), sharex=True)
    for ax, (network, title) in zip(axes.flat, nets):
        subset = [row for row in rows if row["network"] == network]
        for method in methods:
            points = sorted((int(row["n_scenarios"]), limit_time(row)) for row in subset
                            if row["method"] == method)
            ax.plot([point[0] for point in points], [point[1] for point in points],
                    label=METHOD_LABELS[method], color=COLORS[method], marker=MARKERS[method],
                    linewidth=1.6, markersize=4.2)
        ax.axhline(900.0, color="#555555", linestyle="--", linewidth=0.9, label="900 s limit")
        ax.set_yscale("log")
        ax.set_xticks([128, 256, 512, 1000, 2000], labels=["128", "256", "512", "1000", "2000"])
        ax.set_title(title, fontsize=9)
        ax.grid(True, which="both", alpha=0.22, linewidth=0.5)
    axes[1, 0].set_xlabel("scenario count S")
    axes[1, 1].set_xlabel("scenario count S")
    axes[0, 0].set_ylabel("wall time (s, log scale)")
    axes[1, 0].set_ylabel("wall time (s, log scale)")
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, -0.02), fontsize=7.3)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(FIGURES / "fig2_scenario_scaling.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig2_scenario_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"networks": {network: [row for row in rows if row["network"] == network] for network, _ in nets}}


def fig3_pareto() -> dict:
    rows = read_csv(SENS)
    networks = ("polska", "abilene", "nobel-us")
    rhos = (0.0, 0.5, 0.8)
    colors = {0.0: "#0072B2", 0.5: "#E69F00", 0.8: "#009E73"}
    markers = {0.0: "o", 0.5: "s", 0.8: "^"}
    fig, axes = plt.subplots(1, 3, figsize=(8.4, 3.15), sharey=False)
    for ax, network in zip(axes, networks):
        for rho in rhos:
            points = [row for row in rows if row.get("study") == "4A_pareto" and
                      row.get("network") == network and abs(number(row.get("rho"), -1) - rho) < 1e-8]
            points.sort(key=lambda row: 1.0 - number(row.get("alpha"), 0.0))
            x = [100.0 * (1.0 - number(row.get("alpha"), 0.0)) for row in points]
            y = [number(row.get("final_incumbent"), float("nan")) for row in points]
            proved = [proven(row) for row in points]
            ax.plot(x, y, color=colors[rho], linewidth=1.45, linestyle="-", alpha=0.85)
            for xi, yi, is_proven in zip(x, y, proved):
                if math.isnan(yi):
                    continue
                ax.scatter([xi], [yi], marker=markers[rho], s=30,
                           facecolors=colors[rho] if is_proven else "none",
                           edgecolors=colors[rho], linewidths=1.1, zorder=3)
        ax.set_title(network, fontsize=9)
        ax.set_xlabel("service reliability 1 - alpha (%)")
        ax.set_xticks([80, 85, 90, 95, 98])
        ax.grid(True, alpha=0.22, linewidth=0.5)
    axes[0].set_ylabel("PMQM incumbent network cost")
    rho_handles = [plt.Line2D([0], [0], color=colors[r], marker=markers[r], label=f"rho={r:.1f}",
                              linewidth=1.4, markersize=4) for r in rhos]
    fill_handles = [plt.Line2D([0], [0], color="#333333", marker="o", label="proved optimum",
                               markerfacecolor="#333333", linestyle="None", markersize=4),
                    plt.Line2D([0], [0], color="#333333", marker="o", label="incumbent only",
                               markerfacecolor="none", linestyle="None", markersize=4)]
    fig.legend(handles=rho_handles + fill_handles, loc="lower center", ncol=5,
               frameon=False, bbox_to_anchor=(0.5, -0.09), fontsize=7.1)
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(FIGURES / "fig3_pareto_reliability_cost.pdf", bbox_inches="tight")
    fig.savefig(FIGURES / "fig3_pareto_reliability_cost.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    return {"pareto_rows": [row for row in rows if row.get("study") == "4A_pareto"]}


def main() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    summary = {"fig1_performance_profile": fig1_performance_profile(),
               "fig2_scenario_scaling": fig2_scenario_scaling(),
               "fig3_pareto_reliability_cost": fig3_pareto()}
    path = RESULTS / "batch3b_figure_data.json"
    path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Figures written under {FIGURES}")


if __name__ == "__main__":
    main()
