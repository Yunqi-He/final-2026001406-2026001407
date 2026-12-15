"""Sequential reproduction with per-stage logs, using the active Python interpreter."""
import argparse, os, shutil, subprocess, sys, tempfile, time
from datetime import datetime
from pathlib import Path

parser=argparse.ArgumentParser()
parser.add_argument("--figures-only", action="store_true", help="Rebuild experiment plots and summaries using saved data")
parser.add_argument("--rscript", default="Rscript", help="Rscript path when R is not on PATH")
parser.add_argument("--fru-rscript", help="Optional separate Rscript for fru and its matched ranger benchmark")
parser.add_argument("--source", choices=["macOS","Windows"], default="macOS",
                    help="Saved inputs to copy when using --figures-only")
a=parser.parse_args()
root=Path(__file__).resolve().parent.parent
# Both submitted result sets are immutable inputs. Stages use their original
# relative paths in a private working directory, including Rcpp's build cache.
dest=root/".local"/"runs"/datetime.now().strftime("%Y%m%d-%H%M%S-%f")
dest.mkdir(parents=True,exist_ok=False)
print("Output:", dest, flush=True)
steps=[("data_check",[sys.executable,"R/prepare_data.py"]),
 ("small_example",["Rscript","examples/small_example.R"]),
 ("tests",["Rscript","tests/test_rf_openmp.R"]),
 ("modern_r",["Rscript","R/run_modern_benchmarks.R"]),
 ("modern_python",[sys.executable,"R/run_imbalanced_benchmarks.py"]),
 ("fru",["Rscript","R/run_fru_benchmark.R"]),
 ("parallel",["Rscript","R/run_experiments.R"]),
 ("extra",["Rscript","R/run_extra_experiments.R"]),
 ("cost_sensitive",["Rscript","R/run_cost_sensitive_exp.R"]),
 ("preprocessing",["Rscript","R/profile_preprocessing.R"]),
 ("weighted",["Rscript","tests/check_weighted.R","results/check_results.csv"]),
 ("legacy_figures",[sys.executable,"R/plot_results.py"]),
 ("modern_summary",[sys.executable,"R/summarize_modern.py"])]
if a.figures_only: steps = steps[-2:]
with tempfile.TemporaryDirectory(prefix="rf-run-") as work:
    work=Path(work)
    for folder in ["R","src","examples","tests","data"]:
        shutil.copytree(root/folder,work/folder,ignore=shutil.ignore_patterns("__pycache__"))
    results=work/"results"
    if a.figures_only:
        shutil.copytree(root/"results"/a.source,results,ignore=shutil.ignore_patterns("logs","figures"))
    logs=results/"logs"
    logs.mkdir(parents=True)
    try:
        for label,cmd in steps:
            env=os.environ.copy()
            if cmd[0]=="Rscript":
                alternate=label=="fru" and a.fru_rscript
                cmd[0]=a.fru_rscript if alternate else a.rscript
                lib=root/".local"/("R-library-fru" if alternate else "R-library")
                if lib.is_dir():
                    env["R_LIBS"]=os.pathsep.join(filter(None,[str(lib),env.get("R_LIBS")]))
            print("Running",label,flush=True)
            t=time.perf_counter()
            with (logs/(label+".log")).open("wb") as f:
                subprocess.run(cmd,cwd=work,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
            print(f"Completed {label}: {time.perf_counter()-t:.1f}s",flush=True)
    finally:
        shutil.copytree(results,dest,dirs_exist_ok=True)
print("Complete:",dest)
