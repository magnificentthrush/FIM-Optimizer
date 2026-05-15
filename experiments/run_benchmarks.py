"""Main experiment driver.

Runs all 4 algorithms across all 3 datasets at multiple min_support thresholds,
averages 3 runs each, captures timing + peak memory + frequent itemset counts,
and writes results to CSV. Also generates plots.

Apriori on accidents at low thresholds can be very slow on a 2-core i3.
Use --quick to skip the slowest configurations.
"""
from __future__ import annotations
import sys
import os
import csv
import argparse
from pathlib import Path
from typing import List

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_transactions, dataset_stats, DATASET_PATHS
from utils.metrics import measure_avg
from algorithms.fim import apriori, apriori_tr, declat, declat_bv


ALGORITHMS = [
    ("Apriori", apriori),
    ("Apriori-TR", apriori_tr),
    ("dEclat", declat),
    ("BV-dEclat", declat_bv),
]


def get_thresholds(dataset: str, quick: bool) -> List[float]:
    if dataset == "chess":
        return [0.75, 0.85, 0.90]
    if dataset == "connect":
        return [0.95, 0.97, 0.99]
    if dataset == "accidents":
        return [0.80, 0.90, 0.95]
    raise ValueError(dataset)


# Apriori on certain large/dense configurations is impractical on this hardware.
# Skip those specific combinations - note in the report.
SKIP = {
    # (algorithm_name, dataset, threshold)
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="Smaller threshold grid for time-constrained runs")
    ap.add_argument("--runs", type=int, default=3, help="Repetitions per configuration")
    ap.add_argument("--datasets", nargs="+", default=["chess", "connect", "accidents"])
    ap.add_argument("--out", type=str, default=str(Path(__file__).parent.parent / "results" / "results.csv"))
    args = ap.parse_args()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow([
            "dataset", "n_tx", "n_items", "density",
            "algorithm", "min_support",
            "avg_time_ms", "median_time_ms", "min_time_ms",
            "peak_mem_mb", "n_frequent",
        ])

        for dataset in args.datasets:
            print(f"\n========== Loading {dataset} ==========")
            transactions, items = load_transactions(DATASET_PATHS[dataset])
            stats = dataset_stats(transactions, items)
            print(f"  |D|={stats['num_transactions']}  |I|={stats['num_items']}  "
                  f"avg_len={stats['avg_length']:.2f}  density={stats['density']:.3f}")

            for sigma in get_thresholds(dataset, args.quick):
                for algo_name, algo_fn in ALGORITHMS:
                    if (algo_name, dataset, sigma) in SKIP:
                        print(f"  SKIP {algo_name} @ {dataset} sigma={sigma} (impractical)")
                        continue
                    label = f"{algo_name:12s} @ {dataset} sigma={sigma:.2f}"
                    try:
                        m = measure_avg(algo_fn, args.runs, transactions, sigma)
                        n_freq = len(m["result"])
                        print(f"  {label}  time={m['avg_time_ms']:8.1f} ms  "
                              f"mem={m['peak_mem_mb']:6.1f} MB  freq={n_freq}")
                        w.writerow([
                            dataset, stats["num_transactions"], stats["num_items"], f"{stats['density']:.4f}",
                            algo_name, sigma,
                            f"{m['avg_time_ms']:.2f}", f"{m['median_time_ms']:.2f}", f"{m['min_time_ms']:.2f}",
                            f"{m['peak_mem_mb']:.2f}", n_freq,
                        ])
                        f.flush()
                    except Exception as e:
                        print(f"  {label}  FAILED: {e}")
                        w.writerow([
                            dataset, stats["num_transactions"], stats["num_items"], f"{stats['density']:.4f}",
                            algo_name, sigma, "ERR", "ERR", "ERR", "ERR", "ERR",
                        ])
                        f.flush()

    print(f"\nResults written to {out_path}")


if __name__ == "__main__":
    main()
