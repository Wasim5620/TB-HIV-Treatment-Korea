"""Run the supplementary analyses in a new, fully independent working copy."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
from stage_extensions import stage_extensions


def repeat(output, refit=False):
    if not __debug__:
        raise RuntimeError("Run Python with assertions enabled.")
    workspace = stage_extensions(output)
    release = workspace / "BioRelease"
    extras = workspace / "Submission_checks"
    diagnostic = workspace / "Screening_diagnostic"
    care = extras / "Care"
    inference = extras / "Inference"
    screening = extras / "Screening"
    tradeoff = extras / "Tradeoff"
    environment = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
                       NUMBA_NUM_THREADS="1", OMP_NUM_THREADS="1",
                       PYTHONDONTWRITEBYTECODE="1", NUMBA_CACHE_DIR=str(workspace / "jit"))

    def run(folder, *args):
        args = [str(a) for a in args]
        print(f"Working in {folder.name}  {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, "-B", "-X", "utf8", *args], cwd=folder,
                       env=environment, check=True)

    run(release, "Functions/run.py", "--hashes")
    if refit:
        run(diagnostic, "check.py", release)
        run(diagnostic, "report.py")
        run(inference, "run.py")
        run(inference, "external_check.py")
        run(tradeoff, "tradeoff.py", release)
        run(tradeoff, "validate.py", release)
        run(care, "run_care.py")
        run(care / "Bootstrap", "run_bootstrap.py")
        run(care / "Profiles", "run_profiles.py")
    run(inference, "check.py")
    screening_args = ["screen.py", "--release", release, "--fits", diagnostic / "fits.csv"]
    if refit:
        screening_args.append("--refit")
    run(screening, *screening_args)
    run(care, "cross_checks.py")
    if refit:
        run(care, "make_review.py")
    run(care / "Profiles", "check_profiles.py")
    run(extras, "figures.py")
    print("Completed supplementary calculations in", workspace)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New, short directory outside this package")
    parser.add_argument("--refit", action="store_true",
                        help="Also refit the additional scenarios and repeat uncertainty analyses.")
    args = parser.parse_args()
    repeat(args.output, args.refit)
