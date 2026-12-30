"""Run a resumable, serial four-core validation and comparison campaign."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import time
import traceback
from datetime import datetime
import numpy
import scipy
from check_design import verify
from revision_summary import summarize, publish

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("JCC_INSTANCES", ROOT.parent / "pmqm-jcc-nd-v2-results" / "instances")).resolve()
EXE = ROOT / "build/Release/jcc_solver.exe"
LIMIT = 900
MAIN = ("pmqm", "mix", "batch", "first")
DEF = ("plain", "enhanced", "auto")
ABLATION = ("r04_9_S1000", "r06_9_S512", "r07_7_S512", "r12_7_S1000",
            "abilene_S512", "nobel_us_S512", "atlanta_S512", "geant_S256")


def git_revision():
    try:
        return subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True,stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "source-distribution"


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def save(p, value):
    tmp = p.with_suffix(p.suffix+".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    publish(tmp, p)


def read(p):
    return json.loads(p.read_text(encoding="utf-8"))


def options(arm, limit):
    root = arm.startswith("root")
    full = arm in ("pmqm", "strict", "single", "two") or root
    method = ("par_mqm_full" if full or arm in ("metric", "metric_trunc")
              else "luedtke_raw" if arm in ("mix", "raw_prefix")
              else "wouda24" if arm in ("first", "batch")
              else "def_benders" if arm == "auto" else "def")
    flags = {"conditional-mean": full if not root else arm[-2] == "1",
             "node-cuts": full if not root else arm[-1] == "1",
             "root-mqm-warmup": full and not root,
             "root-only": root, "ray-pool": False,
             "prefix-lifting": arm not in ("single", "mix"),
             "two-term": arm == "two", "batch-cuts": arm == "batch",
             "truncation": full or arm == "metric_trunc",
             "plain-def": arm == "plain", "strict-gap": arm == "strict"}
    args = ["--method", method, "--threads", "4", "--timelimit", str(limit),
            "--forcing", "none", "--relax-depth", "-1"]
    for key, enabled in flags.items():
        args.extend(["--"+key, str(int(enabled))])
    return args


def plan():
    main = {p.stem: p for p in DATA.glob("batch*/*.jcc") if p.stem != "polska_S10"}
    if len(main) != 80:
        raise ValueError("unexpected main input set")
    paths = {**main, "polska_S10": DATA/"batch2_sndlib_19/polska_S10.jcc",
             "abilene_S2000": DATA/"batch3b_scaling_sensitivity/scaling_s/abilene_S2000.jcc"}
    paths.update({p.stem: p for p in (ROOT/"tests/fixtures").glob("*.jcc")})
    jobs = {}
    def add(phase, instance, arms, limit=LIMIT):
        path = paths[instance]
        for arm in arms:
            key = instance+"__"+arm
            if key in jobs:
                continue
            jobs[key] = dict(key=key, phase=phase, instance=instance, arm=arm,
                             path=str(path), input_hash=sha(path), limit=limit,
                             args=options(arm, limit))
    for name in ("threshold", "integer_units", "r04_7_S32"):
        add("gate", name, MAIN+DEF+("two", "single", "strict"), 90)
    for name in ("abilene_S128", "abilene_S256"):
        add("verify", name, ("pmqm", "mix"))
    for name in ABLATION + tuple(sorted(main)):
        add("root", name, ("root00", "root10", "root01", "root11"))
    for name in ("r13_7_S128", "r13_7_S256"):
        add("proof", name, ("strict",))
    add("small", "polska_S10", MAIN+DEF)
    for name in ("r13_7_S128", "r13_7_S256", "polska_S128", "polska_S256",
                 "polska_S512", "abilene_S2000", "r06_9_S512", "geant_S256", "france_S256"):
        add("priority", name, ("pmqm", "mix"))
    for name in ("abilene_S128", "abilene_S256"):
        add("autocheck", name, ("auto",))
    for name in ABLATION:
        add("chains", name, ("pmqm", "single", "two"))
    for name in sorted(main):
        # Rotate the lead method, preserving single-process timing.
        add("paired", name, ("mix", "pmqm") if int(sha(main[name])[0], 16)%2 else ("pmqm", "mix"))
    for name in ABLATION:
        add("metric", name, ("mix", "raw_prefix", "metric", "metric_trunc"))
    for name in sorted(main):
        add("wouda", name, ("batch", "first") if int(sha(main[name])[1], 16)%2 else ("first", "batch"))
    eligible = []
    for name, path in sorted(main.items()):
        with path.open() as f:
            _, _, _, a, k, s, *_ = f.readline().split()
        if int(a)*int(k)*int(s) <= 1500000:
            eligible.append(name)
    if len(eligible) != 41:
        raise ValueError("incorrect number of DEF instances")
    for name in eligible:
        add("direct", name, DEF)
    return list(jobs.values()), sorted(main)


def run_one(job, out, binary):
    folder = out/"jobs"/job["key"]
    folder.mkdir(exist_ok=True, parents=True)
    path = Path(job["path"])
    if sha(path) != job["input_hash"] or sha(EXE) != binary:
        raise RuntimeError("inputs or binary changed")
    attempt = len(list(folder.glob("attempt*")))+1
    d = folder/f"attempt{attempt}"
    d.mkdir()
    cmd = [str(EXE), "--input", str(path), *job["args"], "--json-out", str(d/"result.json"),
           "--dump-sol", str(d/"design.json")]
    row = {**job, "start": now(), "binary": binary, "cmd": cmd, "attempt": attempt}
    with (d/"console.log").open("wb") as log:
        try:
            p = subprocess.run(cmd, cwd=d, stdout=log, stderr=subprocess.STDOUT, timeout=job["limit"]+90)
            row["exit"] = p.returncode
            r = read(d/"result.json") if (d/"result.json").exists() else {}
            row["solver"] = r
            if p.returncode or not r or r["error"]:
                row["issue"] = r.get("error") or f"process return {p.returncode}"
            if r.get("has_incumbent"):
                row["verified"] = verify(path, d/"design.json", r)
            if r.get("status_code") in (101, 102) and not row.get("verified"):
                row["issue"] = "unverified optimal status"
            if not job["arm"].startswith("root") and r.get("status_code") not in (101,102,107,108,111,112):
                row.setdefault("issue", f"unexpected status {r.get('status_code')}")
            if job["arm"].startswith("root") and r.get("status") != "root_lp_only":
                row["issue"] = "root did not finish"
        except subprocess.TimeoutExpired:
            row["issue"] = "external timeout"
        except Exception:
            row["issue"] = traceback.format_exc()
    row["end"] = now()
    save(folder/"record.json", row)
    return row


def run(out, gate_only):
    jobs, main = plan()
    if gate_only:
        jobs = [j for j in jobs if j["phase"] == "gate"]
    src = [ROOT/"CMakeLists.txt", *ROOT.glob("src/*.cpp"), *ROOT.glob("include/jcc/*.hpp"),
           ROOT/"tests/test_suite.cpp", *[Path(__file__).with_name(n+".py") for n in ("revision", "revision_summary", "check_design")]]
    manifest = dict(solver_sha256=sha(EXE), cplex_sha256=sha(EXE.with_name("cplex2220.dll")),
                    source={str(f.relative_to(ROOT)): sha(f) for f in src},
                    python=platform.python_version(), numpy=numpy.__version__, scipy=scipy.__version__,
                    base_commit=git_revision(),
                    main=main, jobs=jobs)
    mp = out/"manifest.json"
    if mp.exists():
        previous=read(mp)
        # A commit with an identical frozen snapshot does not change the campaign.
        manifest["base_commit"]=previous["base_commit"]
        if previous != manifest:
            raise RuntimeError("Manifest mismatch. Keep this campaign separate.")
    else:
        save(mp, manifest)
        for f in src:
            target = out/"source"/f.relative_to(ROOT)
            target.parent.mkdir(exist_ok=True,parents=True)
            target.write_bytes(f.read_bytes())
    rows = []
    def checkpoint(state, job=None):
        save(out/"status.json", dict(state=state, updated=now(), pid=os.getpid(), completed=len(rows),
                                    planned=len(jobs), current=job, issues=sum("issue" in r for r in rows)))
    last_phase = None
    for job in jobs:
        if last_phase and last_phase != job["phase"]:
            summarize(out, rows, main)
        last_phase = job["phase"]
        if (out/"PAUSE").exists():
            summarize(out,rows,main)
            checkpoint("paused")
            return
        saved = out/"jobs"/job["key"]/"record.json"
        if saved.exists():
            row = read(saved)
            if (row["binary"] != manifest["solver_sha256"] or
                    any(row.get(k)!=v for k,v in job.items())):
                raise RuntimeError("Resume mismatch: "+job["key"])
        else:
            checkpoint("running", job["key"])
            print(now(), len(rows)+1, "/", len(jobs), job["key"], flush=True)
            row = run_one(job, out, manifest["solver_sha256"])
        rows.append(row)
        if "issue" in row:
            print("ISSUE", row["key"], row["issue"], flush=True)
        if job["phase"]=="gate":
            target = 7744 if job["instance"]=="r04_7_S32" else 13
            if ("issue" in row or row["solver"]["status_code"] not in (101,102) or
                    abs(row["verified"]["cost"]-target)>1e-6):
                raise RuntimeError("gate failed: "+job["key"])
        if len(rows)%10==0:
            summarize(out,rows,main)
        if len(rows)>=3 and all("issue" in r for r in rows[-3:]):
            raise RuntimeError("Three consecutive failed or invalid runs")
    summarize(out,rows,main)
    checkpoint("finished")


if __name__ == "__main__":
    import msvcrt
    parser=argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--gate-only", action="store_true")
    args=parser.parse_args()
    out=args.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    with (out/"run.lock").open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        try:
            run(out, args.gate_only)
        except Exception:
            save(out/"failed.json",dict(time=now(),error=traceback.format_exc()))
            raise
