# PMQM-JCC-ND · v2.0

**An Exact Branch-and-Cut Algorithm for Joint Chance-Constrained Multicommodity Network Design via Metric Projection and Quantile Strengthening**

Choose a minimum-cost set of directed arcs that can route all commodities simultaneously in enough demand scenarios. The input uses equally probable scenarios. For S scenarios, at most floor(αS + 10⁻¹²) may be discarded.

The master problem strengthens its initial relaxation with a conditional mean and node quantiles. A FlowMIS oracle checks active scenarios. Shortest paths on nonnegative arc prices strengthen directional bounds before quantile and mixing separation. A confirmed infeasible candidate can trigger a monotonicity cut when numerical filtering loses every ordinary cut. The solver reports unresolved separation explicitly. The companion archive provides the assumptions and theoretical discussion in `docs/THEORY.md`.

## Build and test

Use 64-bit Windows, Visual Studio 2022 with the C++ workload, an AVX2 CPU, CMake 3.20 or later with the VS 2022 generator, and a licensed IBM ILOG CPLEX Optimization Studio 22.2 installation with the C API and `cplex2220.dll`. The original host exposed physical P cores on logical processors 0, 2, 4 and 6. The solver validates masks 0x01, 0x05 and 0x55 for 1, 2 and 4 threads. Incompatible processor layouts or restricted process masks can fail the affinity check.

From the repository root in PowerShell, set `CPLEX_STUDIO_DIR` to your local Studio installation root. CMake reads this environment variable directly or accepts the explicit cache option shown here.

~~~powershell
cmake -S . -B build -G "Visual Studio 17 2022" -A x64 "-DCPLEX_STUDIO_DIR=$env:CPLEX_STUDIO_DIR"
cmake --build build --config Release --parallel 4
ctest --test-dir build -C Release --output-on-failure -V
~~~

Expect a single registered CTest executable, `jcc_tests`, reporting **13/13 tests passed**. The suite covers candidate rejection, distribution and uncertainty checks, chain selection, graph and separation routines, concurrency, core affinity and small-network enumeration. The three fixtures are in [tests/fixtures](tests/fixtures).

The Python scripts were exercised with Python 3.13.18 and the versions in [requirements.txt](requirements.txt). Python uses SciPy's HiGHS interface. The C++ executable links to the CPLEX C API. Microsoft YaHei or another supported CJK font is needed to render the original Chinese comparison figure.

~~~powershell
python -m pip install -r requirements.txt
$P = "../pmqm-jcc-nd-v2-results"
$D = "$P/instances"
$A = "../paper-audit"
python -B scripts/audit/verify_release.py $P
~~~

Use a sibling directory named `pmqm-jcc-nd-v2-results` for the v2.0 archive. For a different location, change `$P` above and set `$env:JCC_INSTANCES` to the absolute path of its instances folder. Use new output directories outside both release trees.

## Run a single configuration

The [arm definitions](scripts/experiments/revision.py) set every paper switch explicitly. The [single-run command](scripts/experiments/one.py) saves the solver output, raw y and z, console log and independent verification in the chosen directory. Append `--show` to print the native solver options without executing a job.

~~~powershell
$I = "$D/batch2_sndlib_19/abilene_S128.jcc"
python -B scripts/experiments/one.py pmqm $I ../runs-example --threads 4 --limit 900
python -B scripts/experiments/one.py batch $I ../runs-preview --show
~~~

| Arm | Native method | Settings or role |
|---|---|---|
| pmqm | par_mqm_full | Conditional mean, node cuts, one warm-up, metric, truncation and full prefix |
| mix | luedtke_raw | Raw mixing baseline without prefix lifting |
| batch | wouda24 | All active scenarios, batch rejection |
| first | wouda24 | Stop at the first rejecting scenario cut |
| plain | def | Direct model without the extra arc-demand rows |
| enhanced | def | Enhanced direct model |
| auto | def_benders | Enhanced direct model with CPLEX FULL Benders |
| strict | par_mqm_full | PMQM with zero relative and absolute optimality tolerances |
| single | par_mqm_full | PMQM with one term |
| two | par_mqm_full | PMQM with the top and target terms |
| raw_prefix | luedtke_raw | Raw mixing with the prefix rule |
| metric | par_mqm_full | Metric and prefix without truncation or root enhancements |
| metric_trunc | par_mqm_full | Metric, prefix and truncation without root enhancements |
| root00, root10, root01, root11 | par_mqm_full | Initial LP only. Bits select conditional mean and node cuts in that order |

Print the exact CLI for each arm, or use the native example below. The native command only writes solver files. Use the Python wrapper for automatic validation. The two Wouda arms implement the paper's separation strategies in C++ on the same CPLEX platform.

~~~powershell
$arms = "pmqm mix batch first plain enhanced auto strict single two raw_prefix metric metric_trunc root00 root10 root01 root11".Split(" ")
foreach ($arm in $arms) {
    python -B scripts/experiments/one.py $arm $I ../runs-preview --show
}
.\build\Release\jcc_solver.exe --input $I --method par_mqm_full --threads 4 --timelimit 900 --forcing none --relax-depth -1 --conditional-mean 1 --node-cuts 1 --root-mqm-warmup 1 --root-only 0 --ray-pool 0 --prefix-lifting 1 --two-term 0 --batch-cuts 0 --truncation 1 --plain-def 0 --strict-gap 0 --json-out example.json --dump-sol design.json
~~~

## Reproduce the paper tables from the archive

These commands use archived records and the packaged input tree. The statistics do not require a CPLEX installation. Keep Python assertions enabled. Run them in order from this repository.

~~~powershell
python -B scripts/audit/final_audit.py $P $A
python -B scripts/analysis/revision_root.py "$P/core_844_runs" $A
python -B scripts/analysis/supplement_analysis.py "$P/supplement_runs" "$P/core_844_runs" $D $A
python -B scripts/analysis/paired_analysis.py $P $A
python -B scripts/analysis/plot_supplement.py $A $A
~~~

Compare the nine CSV outputs against `tables_csv/`. All published SVG and PNG figures are under `figures/`. Font and renderer choices can affect the files. The analysis scripts target the fixed paper design, including its network sets and original exception records.

To regenerate scenario rows from the archived topology, costs, calibrated capacities and base demands, run the following optional export into a new folder. It uses the stored draw count for nested cases and enforces exact serialization for 94 stochastic inputs. Three gate fixtures are copied unchanged. The export utilities also include native Canad and SNDlib parsers.

~~~powershell
python -B scripts/export/export_v2.py $D ../data_jcc_replay
python -B scripts/audit/verify_release.py $P --recheck supplement
~~~

Choose `--recheck main` or `--recheck all` for a longer LP replay. Every saved design is rounded, checked for budget and cost, and tested in each retained scenario by fixed-design flow LPs with equality at every node, open-arc capacities and nonnegative flow. The residual ceiling is 10⁻⁷. This verifies primal feasibility. It does not certify a lower bound.

## Start a separate solver campaign

The original solver SHA-256 is `29ed948e40ed5b31c062074a901992a0fbcda978e855e2b85ede73b2f6d90baf`. The release distributes sources and reference hashes. A fresh build can differ at the binary level. Keep its output separate from the published archive.

~~~powershell
python -B -u scripts/experiments/revision.py ../runs-gate --gate-only
python -B -u scripts/experiments/revision.py ../runs-core
$H = (Get-FileHash ./build/Release/jcc_solver.exe -Algorithm SHA256).Hash.ToLowerInvariant()
python -B -u scripts/experiments/supplement.py ../runs-supplement --core ../runs-core --data $D --expected $H
~~~

The full campaign contains 844 jobs including its own gates. The supplement requires a completed main campaign with the same binary, runtime and launcher sources. It reuses six 4-thread records and adds 50 jobs. Run campaigns serially. Create an empty `PAUSE` file in the active output directory to stop after a job. Remove it and repeat the same command to resume after checking that the previous process has exited. A manifest mismatch requires a separate destination.

The regular limits are 900 solver seconds plus a 90-second watchdog, relative gap 10⁻⁴, absolute gap 10⁻⁶ and integrality tolerance 10⁻⁹. Gates use 90 solver seconds. Status 101 denotes solver optimality and 102 optimality within tolerance. Status 107 denotes a time limit with an incumbent. Retain all unresolved rows and check bounds against verified feasible costs before drawing conclusions.

## Citation and licensing

Use [CITATION.cff](CITATION.cff) for software metadata. The code is distributed under the [MIT License](LICENSE). IBM CPLEX and external benchmark sources retain their own licensing terms.
