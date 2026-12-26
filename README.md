# PMQM-JCC-ND

Reference C++17 implementation and experiment scripts for **Exact Branch-and-Cut via Single-Ray Metric Projection and Prefix-Lifted Mixing Cuts for Joint Chance-Constrained Network Design**.

The solver models a two-stage, single-source directed network design problem with discrete demand scenarios, fixed arc-opening costs, and a joint chance constraint. Its branch-and-cut implementation uses a persistent Primal-FlowMIS LP oracle, one-ray metric projection across scenarios, Quantile and Mixing cuts, optional coefficient truncation, and a candidate-only prefix-lifted Mixing separator.

## Repository layout

- `src/`, `include/jcc/`: C++17 solver and CPLEX Callable Library interface.
- `tests/`: the unchanged 8-test C++ suite plus its small `r04_7_S32.jcc` test fixture.
- `scripts/export/`: official batch exporters and small shared parsing helpers.
- `scripts/experiments/`: Batch 1, 2, 3A and 3B experiment runners.
- `scripts/analysis/`: batch summarizers and paper figure generator.
- `scripts/audit/`: Abilene truth audit, frozen-binary L4 audit runner, and the separate fixed-DEF forensic source.

The experiment output package is the sibling directory `../pmqm-jcc-nd-results/`. It contains the raw runs, `.jcc` instances, paper CSVs, summary documents and final figures. This code repository intentionally excludes solver binaries, CPLEX libraries, generated scenario data, and result directories.

## Dependencies

- Windows x64, CMake 3.20 or newer, Visual Studio 2022 Build Tools with MSVC, and Ninja (or another CMake generator supported by MSVC).
- IBM ILOG CPLEX Optimization Studio 22.2, installed separately with a valid local license. CPLEX is not included in this repository.
- Python 3.10 or newer for experiment/export/analysis scripts; Python packages are listed in `requirements.txt`.
- Set `CPLEX_STUDIO_DIR` to the local CPLEX Studio root, or pass it to CMake as `-DCPLEX_STUDIO_DIR=...`.

For exporters that need the original Canad `.dow` source directory, set `JCC_SOURCE_ROOT` to a local directory containing `data/R/`. For Batch 2 native SNDlib export, set `JCC_SNDLIB_DATA_ROOT` to a directory containing the native network `.txt` inputs. The Batch 2 calibration exporter also validates against the pilot JCC/audit source; set `JCC_PILOT_DATA_ROOT` and `JCC_PILOT_RESULTS_ROOT` when regenerating that export. These inputs are not downloaded automatically by the formal run scripts. The final `.jcc` instances and recorded κ values are already preserved in the sibling results package.

## Build

From the repository root in PowerShell:

```powershell
$env:CPLEX_STUDIO_DIR = "<local CPLEX Studio 22.2 root>"
cmake -S . -B build/release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --config Release --target jcc_solver jcc_tests
```

The build uses C++17 and MSVC `/W4`, `/EHsc`, `/O2`, `/arch:AVX2`, and `/MD`. CMake locates `cplex2220.lib` and the 22.2 runtime DLL below `CPLEX_STUDIO_DIR`; it does not contain a machine-specific CPLEX path.

## Tests

Run the complete unit suite from the repository root:

```powershell
.\build\release\jcc_tests.exe
```

The suite reports eight named checks: exact Dijkstra; Dinic max-flow/min-cut; tiny `1e-13` capacity and four-thread guard; FlowMIS duality/Metric dominance; Mixing versus brute force; prefix-lift validity/dominance; ray-pool four-thread concurrency; and 1/2/4 P-core affinity mapping.

## Solver methods

`<case.jcc>` is a `JCC_V1` instance. Examples below show the five methods used in the paper. Append `--threads 4 --timelimit 900` for the standard full experiment setting.

```powershell
$case = "<case.jcc>"
.\build\release\jcc_solver.exe --input $case --method def
.\build\release\jcc_solver.exe --input $case --method def_benders
.\build\release\jcc_solver.exe --input $case --method wouda24 --forcing none --relax-depth -1
.\build\release\jcc_solver.exe --input $case --method luedtke_raw --forcing none --relax-depth -1 --conditional-mean 0 --root-mqm-warmup 0 --ray-pool 0 --truncation 0 --node-cuts 0 --prefix-lifting 0
.\build\release\jcc_solver.exe --input $case --method par_mqm_full --forcing none --relax-depth -1 --conditional-mean 1 --root-mqm-warmup 1 --ray-pool 0 --truncation 1 --node-cuts 1 --prefix-lifting 1
```

The normal solver target is `jcc_solver`; the extra forensic C++ file under `scripts/audit/` is a separate diagnostic source and is not compiled into that target.

## Reproducing the paper tables

The precomputed package `../pmqm-jcc-nd-results/` is the source for the paper’s recorded tables and figures. Its `tables_csv/` directory has the final clean exports; `raw_runs/` preserves the result JSON and source CSVs; `instances/` contains the exact `.jcc` inputs used by the formal runs. The package README maps each directory to Tables 2–6B and Figures 1–3.

To rerun solver arms, stage the needed `.jcc` files from the results package into the ignored `data_jcc_batch1/`, `data_jcc_batch2_sndlib/`, `data_jcc_batch3_dense/`, and `data_jcc_batch3b/` directories at this repository root. Configure CPLEX, build `jcc_solver`, then use the matching runner:

| Paper output | Runner | Summarizer/plotter |
|---|---|---|
| Table 2, Canad-R | `python scripts/experiments/run_batch1_canadr.py` | `python scripts/analysis/summarize_batch1.py` |
| Table 3, SNDlib | `python scripts/experiments/run_batch2_sndlib.py` | `python scripts/analysis/summarize_batch2.py` |
| Table 4, dense cases | `python scripts/experiments/run_batch3a_dense.py` and `python scripts/experiments/run_batch3a_autobenders.py` | `python scripts/analysis/summarize_batch3a.py` |
| Tables 5, 6A/6B and Figures 1–3 | `python scripts/experiments/run_batch3b_experiments.py` | `python scripts/analysis/summarize_batch3b.py`, then `python scripts/analysis/plot_paper_figures.py` |

Exporters are under `scripts/export/`. The CPLEX executable and runtime must be built/installed locally; no solver binaries or licensed files are tracked here.

## Published-data caveats

The results package preserves the two Abilene Auto-Benders objective mismatches (S128 and S256) as raw observations, while excluding them from certified-optimum counts. It also records the fixed-design DEF OFF/FULL feasibility checks and the HiGHS scenario audit. Dense classic DEF and other time-limit, memory-limit, and skipped-size-cap statuses remain explicit in the tables.
