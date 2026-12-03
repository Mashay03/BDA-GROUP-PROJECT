
import argparse
import glob
import importlib.util
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "raw"
DATA_FILES = ["Video_Games.jsonl.gz", "meta_Video_Games.jsonl.gz"]
PY_PACKAGES = ["pandas", "pyarrow", "pyspark"]
R_PACKAGES = ["DBI", "RSQLite", "ggplot2", "dplyr", "scales"]


def find_rscript():
    """Rscript is often not on PATH on Windows, so also look in the default install folders."""
    found = shutil.which("Rscript")
    if found:
        return found
    candidates = []
    for base in [os.environ.get("ProgramFiles", r"C:\Program Files"),
                 os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"),
                 os.path.join(os.environ.get("LOCALAPPDATA", ""), "Programs")]:
        candidates += sorted(glob.glob(os.path.join(base, "R", "R-*", "bin", "Rscript.exe")), reverse=True)
    candidates += ["/usr/local/bin/Rscript", "/opt/homebrew/bin/Rscript",
                   "/Library/Frameworks/R.framework/Resources/bin/Rscript", "/usr/bin/Rscript"]
    for c in candidates:
        if os.path.isfile(c):
            return c
    return None


def preflight(steps, rscript):
    problems = []
    if 1 in steps:
        for f in DATA_FILES:
            if not (RAW / f).exists():
                problems.append(f"Missing data file: {RAW / f}\n"
                                f"    Download it from https://amazon-reviews-2023.github.io/ (Video_Games) "
                                f"and put it in {RAW}")
    needed_py = [p for p in PY_PACKAGES if p != "pyspark" or 5 in steps]
    missing_py = [p for p in needed_py if importlib.util.find_spec(p) is None]
    if missing_py:
        problems.append(f"Missing Python packages: {', '.join(missing_py)}\n"
                        f"    Fix: {sys.executable} -m pip install -r requirements.txt")
    if 4 in steps:
        if rscript is None:
            problems.append("R not found. Install R from https://cran.r-project.org/")
        else:
            check = ("pk <- c(" + ", ".join(f'"{p}"' for p in R_PACKAGES) + "); "
                     "m <- pk[!sapply(pk, requireNamespace, quietly = TRUE)]; "
                     "if (length(m)) { cat(paste(m, collapse = ', ')); quit(status = 1) }")
            r = subprocess.run([rscript, "-e", check], capture_output=True, text=True)
            if r.returncode != 0:
                problems.append(f"Missing R packages: {r.stdout.strip() or r.stderr.strip()}\n"
                                f"    Fix (in R): install.packages(c({', '.join(repr(p) for p in R_PACKAGES)}))")
    if 5 in steps and shutil.which("java") is None and not os.environ.get("JAVA_HOME"):
        problems.append("Java not found (needed by Spark in step 5). Install Java 17 and set JAVA_HOME.")
    return problems


def main():
    ap = argparse.ArgumentParser(description="Run the Phase 2 pipeline.")
    ap.add_argument("--from", dest="start", type=int, default=1, choices=range(1, 6), help="first step to run (1-5)")
    ap.add_argument("--only", type=int, choices=range(1, 6), help="run just this step")
    ap.add_argument("--limit", type=int, help="ingest only the first N reviews (quick test); products are always loaded in full")
    args = ap.parse_args()
    os.chdir(ROOT)

    rscript = find_rscript()
    ingest = [sys.executable, "src/01_ingest.py"] + (["--limit", str(args.limit)] if args.limit else [])
    all_steps = {
        1: ("Ingest raw JSONL -> Parquet", ingest),
        2: ("Clean and pre-process", [sys.executable, "src/02_clean.py"]),
        3: ("Load into SQLite + validate", [sys.executable, "src/03_load_sql.py"]),
        4: ("EDA figures (R / ggplot2)", [rscript or "Rscript", "src/04_eda.R"]),
        5: ("Preliminary ALS (Spark)", [sys.executable, "src/05_als_baseline.py"]),
    }
    steps = [args.only] if args.only else list(range(args.start, 6))

    print(f"Repo   : {ROOT}\nPython : {sys.executable}\nRscript: {rscript or 'not found'}\n")
    problems = preflight(steps, rscript)
    if problems:
        print("Cannot start - fix these first:\n")
        for p in problems:
            print(" - " + p)
        sys.exit(1)

    t_all = time.time()
    for n in steps:
        name, cmd = all_steps[n]
        print(f"\n[{n}/5] {name}\n" + "-" * 60, flush=True)
        t0 = time.time()
        result = subprocess.run(cmd, cwd=ROOT)
        if result.returncode != 0:
            print(f"\nPipeline stopped: step {n} ({name}) failed - see the error above.")
            print(f"After fixing it, resume with:  python pipeline.py --from {n}")
            sys.exit(result.returncode)
        print(f"[{n}/5] done in {time.time() - t0:.0f}s")

    print(f"\nAll done in {(time.time() - t_all) / 60:.1f} min. "
          f"Figures: outputs/figures/   Reports: reports/")


if __name__ == "__main__":
    main()
