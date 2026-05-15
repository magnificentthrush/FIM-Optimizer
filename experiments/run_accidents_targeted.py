"""Targeted accidents-only benchmark.

Apriori on accidents at low thresholds is extremely slow (51 min at 80%).
We use a tiered strategy:
  * Apriori / Apriori-TR: only at 90% and 95% (fast enough).
  * dEclat / BV-dEclat: at 80%, 90%, 95% (always fast).
"""
import sys, os, csv
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_transactions, dataset_stats, DATASET_PATHS
from utils.metrics import measure_avg
from algorithms.fim import apriori, apriori_tr, declat, declat_bv


CONFIGS = [
    (0.80, [("dEclat", declat), ("BV-dEclat", declat_bv)]),
    (0.90, [("Apriori", apriori), ("Apriori-TR", apriori_tr), ("dEclat", declat), ("BV-dEclat", declat_bv)]),
    (0.95, [("Apriori", apriori), ("Apriori-TR", apriori_tr), ("dEclat", declat), ("BV-dEclat", declat_bv)]),
]


def main():
    proj = Path(__file__).parent.parent
    out_path = proj / "results" / "results.csv"
    transactions, items = load_transactions(DATASET_PATHS["accidents"])
    stats = dataset_stats(transactions, items)
    print(f"|D|={stats['num_transactions']}  |I|={stats['num_items']}  "
          f"density={stats['density']:.3f}")

    # Append mode - keeping existing rows in results.csv
    file_exists = out_path.exists()
    with out_path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        for sigma, algos in CONFIGS:
            for algo_name, algo_fn in algos:
                label = f"{algo_name:12s} accidents sigma={sigma:.2f}"
                try:
                    m = measure_avg(algo_fn, 2, transactions, sigma)
                    print(f"  {label}  time={m['avg_time_ms']:9.1f} ms  "
                          f"mem={m['peak_mem_mb']:6.1f} MB  freq={len(m['result'])}")
                    w.writerow([
                        "accidents", stats["num_transactions"], stats["num_items"], f"{stats['density']:.4f}",
                        algo_name, sigma,
                        f"{m['avg_time_ms']:.2f}", f"{m['median_time_ms']:.2f}", f"{m['min_time_ms']:.2f}",
                        f"{m['peak_mem_mb']:.2f}", len(m["result"]),
                    ])
                    f.flush()
                except Exception as e:
                    print(f"  {label} FAILED: {e}")


if __name__ == "__main__":
    main()
