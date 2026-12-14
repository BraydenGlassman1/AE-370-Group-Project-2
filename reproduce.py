"""One entry point for the verification, numerical study and figure generation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def execute(name, *args):
    print("Running",name,*args,flush=True)
    env=dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    subprocess.run([sys.executable,str(ROOT/name),*args],cwd=ROOT,env=env,check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers",type=int,default=min(os.cpu_count() or 1,4),
                        help="Number of independent solver processes")
    parser.add_argument("--reuse-sweep",action="store_true",
                        help="Use the existing map and corner data instead of recomputing them")
    args=parser.parse_args()
    if args.workers<1:
        parser.error("Choose at least one worker.")
    execute("verify.py")
    if not args.reuse_sweep:
        execute("run_sweep.py","--workers",str(args.workers))
    execute("peaks.py")
    execute("summarize.py")
    execute("plot_sweep.py")
