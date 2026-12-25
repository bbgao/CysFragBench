"""Run the archived manuscript sensitivity experiments from the repository root."""
import argparse
import importlib.metadata as md
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
TASKS = ("controls", "butina", "grid", "rank", "linear", "tuned", "cr2")


def worker(a):
    sys.path.insert(0, str(HERE))
    from experiments import run_models
    from audit import sha, check
    a.pilot = False
    a.fasta = ROOT / "inputs/human.fasta"
    a.merged = ROOT / "work/prepare/03_merged"
    a.esm = ROOT / "work/sites_esm650.npz"
    a.af = ROOT / "work/af_cache_v2/site_af.npz"
    out = ROOT / "work/v5" / a.task
    out.mkdir(parents=True, exist_ok=True)
    state = out / "settings.json"
    spec = dict(task=a.task, jobs=a.jobs, python=sys.version,
                versions={n: md.version(n) for n in ["rdkit","pandas","numpy","scipy","scikit-learn","lightgbm"]},
                files={p.name:sha(p) for p in HERE.iterdir() if p.suffix in (".py",".json",".csv")})
    if state.exists():
        check(json.loads(state.read_text())==spec, "Environment or settings changed. Archive the old task directory first.")
    else:
        check(not any(out.iterdir()), "Unexpected files in output directory")
        state.write_text(json.dumps(spec,indent=2))
    run_models(a,out)
    (out/"COMPLETE").write_text(sha(out/"comparisons.csv"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--task",choices=TASKS,required=True)
    p.add_argument("--jobs",type=int,default=8)
    p.add_argument("--worker",action="store_true",help=argparse.SUPPRESS)
    a=p.parse_args()
    if a.jobs<1:
        p.error("jobs must be positive")
    if a.worker:
        worker(a)
    else:
        # Avoid stale imports when using Spyder across several pipeline versions.
        subprocess.run([sys.executable,"-u",str(HERE/"run.py"),"--worker","--task",a.task,
                        "--jobs",str(a.jobs)],cwd=ROOT,check=True)


if __name__=="__main__":
    main()
