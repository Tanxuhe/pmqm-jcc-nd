"""Shared native SNDlib parser and calibration helpers used by formal exporters."""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from scripts.export.canad_loader import Arc, Commodity, Instance

NETWORKS = {
    "polska": {"file": "polska.txt", "scenarios": 512, "expected": (12, 18, 66)},
    "abilene": {"file": "abilene.txt", "scenarios": 512, "expected": (12, 15, 132)},
    "nobel-us": {"file": "nobel-us.txt", "scenarios": 512, "expected": (14, 21, 91)},
    "atlanta": {"file": "atlanta.txt", "scenarios": 256, "expected": (15, 22, 210)},
    "geant": {"file": "geant.txt", "scenarios": 512, "expected": (22, 36, 462)},
    "france": {"file": "france.txt", "scenarios": 256, "expected": (25, 45, 300)},
}


@dataclass
class SndNetwork:
    name: str
    node_names: list[str]
    arcs: list[Arc]
    commodities: list[Commodity]
    n_undirected_links: int
    skipped_demands: list[str]
    cost_fallbacks: list[dict]
    link_model: str
    demand_model: str


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sections(text: str) -> dict[str, list[str]]:
    result: dict[str, list[str]] = {}
    current: str | None = None
    for raw in text.splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if current is None:
            match = re.match(r"^([A-Z_]+)\s*\($", line)
            if match:
                current = match.group(1)
                result[current] = []
        elif line == ")":
            current = None
        else:
            result[current].append(line)
    return result


def parse_network(path: Path, name: str) -> SndNetwork:
    text = Path(path).read_text(encoding="utf-8", errors="strict")
    parts = sections(text)
    node_names = []
    for line in parts.get("NODES", []):
        match = re.match(r"^(\S+)\s*\(\s*[^\s)]+\s+[^\s)]+\s*\)", line)
        if match:
            node_names.append(match.group(1))
    if not node_names:
        raise ValueError(f"{path}: no NODES records parsed")
    node_index = {node: index for index, node in enumerate(node_names)}
    embedded_link = re.search(r"LINK_MODEL\s*[:=]\s*([A-Z_]+)", text, re.IGNORECASE)
    embedded_demand = re.search(r"DEMAND_MODEL\s*[:=]\s*([A-Z_]+)", text, re.IGNORECASE)
    link_model = embedded_link.group(1).upper() if embedded_link else "UNDIRECTED_ASSUMED_BY_PILOT"
    demand_model = embedded_demand.group(1).upper() if embedded_demand else "ONE_DIRECTED_ROW_PER_NATIVE_DEMAND"
    undirected = not embedded_link or link_model in ("UNDIRECTED", "BIDIRECTED")
    arcs: list[Arc] = []
    n_links = 0
    cost_fallbacks = []
    number = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
    link_re = re.compile(
        rf"^(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s+({number})\s+({number})\s+({number})\s+({number})\s*\(([^)]*)\)"
    )
    for line in parts.get("LINKS", []):
        match = link_re.match(line)
        if not match:
            raise ValueError(f"{path}: cannot parse LINK record: {line}")
        link_id, source, target = match.group(1, 2, 3)
        preinstalled_cap = float(match.group(4))
        setup_cost = float(match.group(7))
        module_tokens = match.group(8).split()
        modules = []
        for offset in range(0, len(module_tokens) - 1, 2):
            cap_token, cost_token = module_tokens[offset], module_tokens[offset + 1]
            if cap_token.upper() == "UNLIMITED":
                continue
            modules.append((float(cap_token), float(cost_token)))
        if len(module_tokens) % 2:
            raise ValueError(f"{path}: malformed capacity-cost list for {link_id}")
        if modules:
            largest_cap, largest_cost = max(modules, key=lambda pair: pair[0])
            capacity = largest_cap
            first_module_cost = modules[0][1]
        else:
            capacity = preinstalled_cap
            largest_cost = 0.0
            first_module_cost = 0.0
        fixed_cost = setup_cost + first_module_cost
        fallback = None
        if fixed_cost == 0.0:
            fixed_cost = largest_cost
            fallback = "largest_module_cost"
        if fixed_cost == 0.0:
            fixed_cost = 100.0
            fallback = "constant_100"
        if capacity <= 0.0:
            raise ValueError(f"{path}: no positive finite capacity available for {link_id}")
        if fallback:
            cost_fallbacks.append({"link_id": link_id, "fallback": fallback, "fixed_cost": fixed_cost})
        if source not in node_index or target not in node_index or source == target:
            raise ValueError(f"{path}: invalid link endpoints for {link_id}")
        n_links += 1
        tail, head = node_index[source], node_index[target]
        arcs.append(Arc(tail, head, 0.0, capacity, fixed_cost))
        if undirected:
            arcs.append(Arc(head, tail, 0.0, capacity, fixed_cost))

    commodities: list[Commodity] = []
    skipped = []
    demand_re = re.compile(rf"^(\S+)\s*\(\s*(\S+)\s+(\S+)\s*\)\s+({number})\s+({number})\s+(\S+)")
    for line in parts.get("DEMANDS", []):
        match = demand_re.match(line)
        if not match:
            raise ValueError(f"{path}: cannot parse DEMAND record: {line}")
        demand_id, source, target = match.group(1, 2, 3)
        routing_unit, demand_value = float(match.group(4)), float(match.group(5))
        amount = routing_unit * demand_value
        if source == target or amount <= 0.0:
            skipped.append(demand_id)
            continue
        if source not in node_index or target not in node_index:
            raise ValueError(f"{path}: unknown demand endpoint for {demand_id}")
        commodities.append(Commodity(node_index[source], node_index[target], amount))
    if not commodities:
        raise ValueError(f"{path}: no positive demand records parsed")
    return SndNetwork(name, node_names, arcs, commodities, n_links, skipped, cost_fallbacks,
                      link_model, demand_model)


def make_instance(network: SndNetwork) -> Instance:
    return Instance(network.name, len(network.node_names), tuple(network.arcs), tuple(network.commodities))


def minimum_congestion_model(network: SndNetwork):
    n_nodes = len(network.node_names)
    n_arcs = len(network.arcs)
    n_commodities = len(network.commodities)
    x_count = n_arcs * n_commodities
    rho_index = x_count
    eq_rows = []
    eq_cols = []
    eq_values = []
    for k, commodity in enumerate(network.commodities):
        row_offset = k * n_nodes
        for arc_id, arc in enumerate(network.arcs):
            variable = k * n_arcs + arc_id
            eq_rows.extend((row_offset + arc.tail, row_offset + arc.head))
            eq_cols.extend((variable, variable))
            eq_values.extend((1.0, -1.0))
    aub_rows = []
    aub_cols = []
    aub_values = []
    for arc_id, arc in enumerate(network.arcs):
        for k in range(n_commodities):
            aub_rows.append(arc_id)
            aub_cols.append(k * n_arcs + arc_id)
            aub_values.append(1.0)
        aub_rows.append(arc_id)
        aub_cols.append(rho_index)
        aub_values.append(-arc.capacity)
    a_eq = coo_matrix((eq_values, (eq_rows, eq_cols)), shape=(n_nodes * n_commodities, x_count + 1)).tocsr()
    a_ub = coo_matrix((aub_values, (aub_rows, aub_cols)), shape=(n_arcs, x_count + 1)).tocsr()
    objective = np.zeros(x_count + 1, dtype=float)
    objective[rho_index] = 1.0
    return objective, a_ub, np.zeros(n_arcs, dtype=float), a_eq


def solve_rho_scenarios(network: SndNetwork, demand_scenarios: np.ndarray) -> tuple[float, int, list[float]]:
    objective, a_ub, b_ub, a_eq = minimum_congestion_model(network)
    n_nodes = len(network.node_names)
    n_commodities = len(network.commodities)
    values = []
    for scenario_index, demand in enumerate(demand_scenarios):
        b_eq = np.zeros(n_nodes * n_commodities, dtype=float)
        for k, (commodity, amount) in enumerate(zip(network.commodities, demand)):
            row = k * n_nodes
            b_eq[row + commodity.origin] = float(amount)
            b_eq[row + commodity.destination] = -float(amount)
        result = linprog(objective, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq,
                         bounds=(0.0, None), method="highs-ds", options={"presolve": True})
        if not result.success:
            raise RuntimeError(f"{network.name}: congestion LP failed at scenario {scenario_index}: {result.message}")
        values.append(float(result.fun))
        if (scenario_index + 1) % 128 == 0:
            print(f"[RHO] {network.name} {scenario_index + 1}/{len(demand_scenarios)} current_max={max(values):.6f}", flush=True)
    maximum_index = max(range(len(values)), key=values.__getitem__)
    return max(values), maximum_index, values


def write_jcc(path: Path, network: SndNetwork, scenarios_payload: dict,
              scaled_capacity: list[float], alpha: float = 0.10) -> None:
    demand = np.asarray(scenarios_payload["demand"], dtype=float)
    scenario_count = demand.shape[0]
    lines = [f"JCC_V1 {network.name} {len(network.node_names)} {len(network.arcs)} "
             f"{len(network.commodities)} {scenario_count} {alpha} 42", "ARCS"]
    for arc, capacity in zip(network.arcs, scaled_capacity):
        lines.append(f"{arc.tail} {arc.head} {arc.fixed_cost:.15g} {capacity:.15g}")
    lines.append("COMMODITIES")
    for commodity in network.commodities:
        lines.append(f"{commodity.origin} {commodity.destination} {commodity.demand:.15g}")
    lines.append("SCENARIOS")
    probability = 1.0 / scenario_count
    for values in demand:
        lines.append(" ".join([f"{probability:.15g}"] + [f"{float(x):.15g}" for x in values]))
    Path(path).write_text("\n".join(lines) + "\n", encoding="ascii")
