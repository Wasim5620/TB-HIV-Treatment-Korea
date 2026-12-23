"""Share of the benchmark gap closed by immediate TB treatment during ART.

For each fitted model and each benchmark year (2030 and 2035) this script reads
the projected annual first-episode rates per 100,000 under immediate treatment (A)
and delayed treatment (B) from Results/Assessment/notification_comparison.csv and
calculates

    gap          = B - benchmark          (rate per 100,000 above the benchmark)
    reduction    = B - A                  (rate per 100,000 removed by immediate treatment)
    share_closed = 100 * reduction / gap  (percent of the gap closed)

The benchmarks are 20% (2030) and 10% (2035) of the observed 2015 notification
rate among Korean nationals. No model is refitted; the saved projections are used.

Run from the package root:

    python -B Functions/benchmark_gap.py            # print the table and check the saved file
    python -B Functions/benchmark_gap.py --out DIR  # also write benchmark_gap.csv into a new folder
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Results" / "Assessment" / "notification_comparison.csv"
SAVED = ROOT / "Results" / "Benchmark_gap" / "benchmark_gap.csv"
LABELS = {"Revised 9": "M9", "Revised 10": "M10", "Revised 11": "M11", "Combined 11": "M11 combined"}


def benchmark_gap(source=SOURCE):
    """Return one row per model and benchmark year."""
    t = pd.read_csv(source)
    t = t[t.benchmark.notna()].copy()
    if sorted(t.year.unique()) != [2030, 2035] or set(t.structure) != set(LABELS):
        raise ValueError("Unexpected benchmark years or model labels")
    t["model"] = t.structure.map(LABELS)
    t["gap"] = t.B - t.benchmark
    t["reduction"] = t.B - t.A
    if (t.gap <= 0).any() or (t.reduction < 0).any():
        raise ValueError("A projection is at or below its benchmark, or A exceeds B")
    t["share_closed_pct"] = 100 * t.reduction / t.gap
    return t[["model", "year", "benchmark", "A", "B", "gap", "reduction", "share_closed_pct"]].reset_index(drop=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, help="New folder for benchmark_gap.csv")
    opt = parser.parse_args()
    table = benchmark_gap()
    print(table.round(4).to_string(index=False))
    if opt.out:
        opt.out.mkdir(parents=True)
        table.to_csv(opt.out / "benchmark_gap.csv", index=False)
        print("Wrote", opt.out / "benchmark_gap.csv")
    if SAVED.is_file():
        saved = pd.read_csv(SAVED)
        assert list(saved.model) == list(table.model) and list(saved.year) == list(table.year)
        np.testing.assert_allclose(saved.drop(columns="model").to_numpy(float),
                                   table.drop(columns="model").to_numpy(float), rtol=1e-9, atol=1e-12)
        print("The saved benchmark_gap.csv matches this calculation.")
