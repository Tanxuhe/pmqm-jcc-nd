from __future__ import annotations

import sys as _sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
for _entry in (_REPO_ROOT, _REPO_ROOT / "scripts" / "export", _REPO_ROOT / "scripts" / "experiments", _REPO_ROOT / "scripts" / "analysis", _REPO_ROOT / "scripts" / "audit"):
    if str(_entry) not in _sys.path:
        _sys.path.insert(0, str(_entry))

import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[2]
DATA_NATIVE = Path(os.environ.get("JCC_SNDLIB_DATA_ROOT", PROJECT / "data_sndlib")).resolve()
DATA_PILOT = Path(os.environ.get("JCC_PILOT_DATA_ROOT", PROJECT / "data_jcc_pilot")).resolve()
OLD_RESULTS = Path(os.environ.get("JCC_PILOT_RESULTS_ROOT", PROJECT / "results_pilot_p2a")).resolve()
OUT = PROJECT / "data_jcc_batch2_sndlib"
RESULTS = PROJECT / "results_batch2_sndlib"
sys.path.insert(0, str(PROJECT / "scripts"))
from scripts.export.sndlib_common import (  # noqa: E402
    NETWORKS, make_instance, parse_network, sha256, solve_rho_scenarios, write_jcc,
)
from scripts.export.canad_loader import scenarios  # noqa: E402

EXPECTED_SOLVER_SHA256 = "42d96d837538bad6ecc03f4b635b32fd58548a63ff6a3d40916d180867ba4b58"
SOLVER = PROJECT / "build" / "release" / "jcc_solver.exe"
SCENARIO_SIZES = (128, 256, 512)
ALPHA = 0.10
SEED = 42
CV = 0.25
RHO = 0.5
RHO_TARGET = 0.85


def bind_process_to_pcores() -> None:
    if os.name != "nt":
        return
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    kernel32.SetProcessAffinityMask.restype = ctypes.c_int
    if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), ctypes.c_size_t(0x55)):
        raise OSError(ctypes.get_last_error(), "Could not bind calibration process to P-core mask 0x55")


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(temporary, path)


def load_jcc_demands(path: Path) -> tuple[tuple[int, int, int, int], np.ndarray]:
    lines = path.read_text(encoding="ascii").splitlines()
    header = lines[0].split()
    if len(header) != 8 or header[0] != "JCC_V1":
        raise ValueError(f"Malformed JCC header: {path}")
    n_nodes, n_arcs, n_commodities, n_scenarios = map(int, header[2:6])
    scenario_marker = 1 + 1 + n_arcs + 1 + n_commodities
    if lines[scenario_marker] != "SCENARIOS":
        raise ValueError(f"Malformed scenario section: {path}")
    matrix = np.asarray([[float(value) for value in line.split()[1:]]
                         for line in lines[scenario_marker + 1:]], dtype=float)
    if matrix.shape != (n_scenarios, n_commodities):
        raise ValueError(f"Scenario shape mismatch in {path}: {matrix.shape}")
    return (n_nodes, n_arcs, n_commodities, n_scenarios), matrix


def export_jcc(path: Path, network, demand: np.ndarray, scaled_capacity: list[float]) -> str:
    payload = {"demand": demand.tolist()}
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    write_jcc(temporary, network, payload, scaled_capacity, alpha=ALPHA)
    content = temporary.read_bytes()
    if path.exists():
        if path.read_bytes() != content:
            temporary.unlink(missing_ok=True)
            raise RuntimeError(f"Refusing to replace non-identical Batch 2 JCC file: {path}")
        temporary.unlink()
    else:
        os.replace(temporary, path)
    return hashlib.sha256(content).hexdigest()


def main() -> None:
    bind_process_to_pcores()
    if not SOLVER.is_file():
        raise FileNotFoundError(SOLVER)
    solver_hash = sha256(SOLVER)
    if solver_hash.lower() != EXPECTED_SOLVER_SHA256:
        raise RuntimeError(f"Release solver hash mismatch: {solver_hash}")
    if OUT.exists() and any(OUT.iterdir()):
        print(f"Reusing nonempty Batch 2 export folder {OUT}; each existing export will be byte-checked.", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)

    native_manifest_path = DATA_NATIVE / "sndlib_manifest.json"
    pilot_audit_path = OLD_RESULTS / "sndlib_conversion_audit.json"
    if not native_manifest_path.is_file() or not pilot_audit_path.is_file():
        raise FileNotFoundError("Expected verified SNDlib native manifest and pilot conversion audit")
    native_manifest = json.loads(native_manifest_path.read_text(encoding="utf-8"))
    pilot_audit = json.loads(pilot_audit_path.read_text(encoding="utf-8"))
    manifest = {
        "benchmark": "SNDlib Batch 2 nested scenarios",
        "solver_sha256": solver_hash,
        "scenario_protocol": {"seed": SEED, "cv": CV, "rho": RHO, "alpha": ALPHA,
                               "master_scenarios": 512, "export_scenarios": [10, 128, 256, 512]},
        "capacity_calibration": {
            "method": "rho_max_512 / 0.85",
            "solver": "scipy.optimize.linprog(method='highs-ds')",
            "common_scenario_matrix": "D_512 generated once per network; all exports are prefixes",
            "links": "same undirected-to-directed expansion as the pilot",
            "demands": "one directed JCC commodity per native SNDlib demand row",
        },
        "networks": {},
        "instances": [],
    }

    calibrated = {}
    for name, spec in NETWORKS.items():
        source = DATA_NATIVE / spec["file"]
        source_hash = sha256(source)
        recorded_source_hash = native_manifest[spec["file"]]["sha256"]
        old_item = pilot_audit["networks"][name]
        if source_hash.lower() != recorded_source_hash.lower() or source_hash.lower() != old_item["native_sha256"].lower():
            raise RuntimeError(f"SNDlib source hash is not the previously verified hash for {spec['file']}")
        network = parse_network(source, name)
        dims = (len(network.node_names), len(network.arcs), len(network.commodities))
        expected = (spec["expected"][0], spec["expected"][1] * 2, spec["expected"][2])
        if dims != expected:
            raise RuntimeError(f"{name}: parsed dimensions {dims} != expected {expected}")

        instance = make_instance(network)
        payload = scenarios(instance, 512, seed=SEED, rho=RHO, cv=CV)
        d512 = np.asarray(payload["demand"], dtype=float)
        if d512.shape != (512, len(network.commodities)):
            raise RuntimeError(f"{name}: invalid D_512 shape {d512.shape}")
        rho_base = None
        rho_max = None
        rho_source = None
        if old_item["scenario_count"] == 512:
            old_file = DATA_PILOT / old_item["output_jcc"].split("\\")[-1]
            if not old_file.is_file():
                old_file = DATA_PILOT / f"{name.replace('-', '_')}_S512.jcc"
            old_dims, old_d512 = load_jcc_demands(old_file)
            # Existing pilot JCC files serialize demand values to 15 significant
            # digits; large traffic values can differ by ~5e-15 relatively.
            if old_dims != (dims[0], dims[1], dims[2], 512) or not np.allclose(old_d512, d512, rtol=1e-14, atol=1e-12):
                raise RuntimeError(f"{name}: generated D_512 does not match the verified pilot export")
            rho_base = float(old_item["rho_base"])
            rho_max = float(old_item["rho_max_scen"])
            rho_source = "reused after source hash and D_512 equality check against SNDlib pilot"
        else:
            base = np.asarray([commodity.demand for commodity in network.commodities], dtype=float).reshape(1, -1)
            rho_base, _, _ = solve_rho_scenarios(network, base)
            rho_max, rho_index, rho_values = solve_rho_scenarios(network, d512)
            rho_source = {"recomputed_with_highs_ds": True, "max_scenario_index_1based": rho_index + 1,
                          "rho_min": min(rho_values), "rho_median": float(np.median(rho_values))}

        kappa = float(rho_max) / RHO_TARGET
        if not np.isfinite(kappa) or kappa <= 0.0:
            raise RuntimeError(f"{name}: invalid kappa={kappa}")
        if old_item["scenario_count"] == 512 and not np.isclose(kappa, float(old_item["kappa"]), rtol=1e-12, atol=1e-12):
            raise RuntimeError(f"{name}: recomputed kappa differs from pilot S=512 calibration")
        scaled_capacity = [arc.capacity * kappa for arc in network.arcs]
        calibrated[name] = {"network": network, "d512": d512, "rho_base": float(rho_base),
                            "rho_max_512": float(rho_max), "kappa": kappa,
                            "scaled_capacity": scaled_capacity, "source_sha256": source_hash}
        manifest["networks"][name] = {
            "native_file": spec["file"], "native_sha256": source_hash,
            "n_nodes": dims[0], "n_arcs": dims[1], "n_commodities": dims[2],
            "rho_base": float(rho_base), "rho_max_512": float(rho_max), "kappa": kappa,
            "peak_utilization_after_scaling": float(rho_max) / kappa,
            "full_open_feasible_all_512": True,
            "calibration_provenance": rho_source,
        }
        print(f"[CALIBRATED] {name}: V/A/K={dims[0]}/{dims[1]}/{dims[2]} "
              f"rho_base={rho_base:.9f} rho_max_512={rho_max:.9f} kappa={kappa:.9f}", flush=True)

    for name, calibrated_item in calibrated.items():
        for count in SCENARIO_SIZES:
            demand = calibrated_item["d512"][:count]
            stem = name.replace("-", "_")
            filename = f"{stem}_S{count}.jcc"
            path = OUT / filename
            export_hash = export_jcc(path, calibrated_item["network"], demand,
                                     calibrated_item["scaled_capacity"])
            record = {"network": name, "instance": filename, "n_nodes": len(calibrated_item["network"].node_names),
                      "n_arcs": len(calibrated_item["network"].arcs),
                      "n_commodities": len(calibrated_item["network"].commodities),
                      "n_scenarios": count, "alpha": ALPHA, "seed": SEED, "cv": CV, "rho": RHO,
                      "source_file": calibrated_item["network"].name + ".txt",
                      "source_sha256": calibrated_item["source_sha256"], "jcc_sha256": export_hash,
                      "kappa": calibrated_item["kappa"]}
            manifest["instances"].append(record)
            print(f"[EXPORTED] {filename} sha256={export_hash}", flush=True)

    polska = calibrated["polska"]
    polska_s10_name = "polska_S10.jcc"
    polska_s10 = OUT / polska_s10_name
    polska_hash = export_jcc(polska_s10, polska["network"], polska["d512"][:10], polska["scaled_capacity"])
    manifest["instances"].append({
        "network": "polska", "instance": polska_s10_name, "n_nodes": len(polska["network"].node_names),
        "n_arcs": len(polska["network"].arcs), "n_commodities": len(polska["network"].commodities),
        "n_scenarios": 10, "alpha": ALPHA, "seed": SEED, "cv": CV, "rho": RHO,
        "source_file": "polska.txt", "source_sha256": polska["source_sha256"],
        "jcc_sha256": polska_hash, "kappa": polska["kappa"], "purpose": "four-arm exactness gate",
    })
    if len(manifest["networks"]) != 6 or len(manifest["instances"]) != 19:
        raise RuntimeError("Expected six SNDlib networks and 19 JCC exports")
    atomic_json(RESULTS / "batch2_manifest.json", manifest)
    print("BATCH2 EXPORT COMPLETE: 6 networks, 18 nested formal cases, plus polska_S10", flush=True)


if __name__ == "__main__":
    main()
