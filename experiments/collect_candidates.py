"""Collect candidate-count metric for Apriori and Apriori-TR on existing configs,
and run Connect @85% and @90% for all four algorithms with a 10-minute timeout.

This is additive: it only writes to candidates.csv and appends Connect 85/90 rows
to results.csv. Existing timing rows are left untouched (per the issue brief).
"""
from __future__ import annotations
import sys
import os
import csv
import time
from pathlib import Path
from multiprocessing import Process, Queue

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.data_loader import load_transactions, dataset_stats, DATASET_PATHS
from algorithms.fim import apriori, apriori_tr, declat, declat_bv

ALGOS_HORIZONTAL = [("Apriori", apriori), ("Apriori-TR", apriori_tr)]
ALGOS_ALL = [
    ("Apriori", apriori),
    ("Apriori-TR", apriori_tr),
    ("dEclat", declat),
    ("BV-dEclat", declat_bv),
]

EXISTING_CONFIGS = [
    ("chess", 0.75),
    ("chess", 0.85),
    ("chess", 0.90),
    ("connect", 0.95),
    ("connect", 0.97),
    ("connect", 0.99),
    ("accidents", 0.90),
    ("accidents", 0.95),
]

NEW_CONNECT = [0.85, 0.90]
TIMEOUT_S = 600  # 10-minute hard cap for new Connect Apriori/Apriori-TR runs


def _stats_worker(q: Queue, fn, transactions, sigma):
    t0 = time.perf_counter()
    result = fn(transactions, sigma, return_stats=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    q.put((result, elapsed_ms))


def run_with_timeout(fn, transactions, sigma, timeout_s):
    """Returns (n_frequent, total_candidates, max_depth, elapsed_ms) or ('TIMEOUT', None, None, None)."""
    q: Queue = Queue()
    p = Process(target=_stats_worker, args=(q, fn, transactions, sigma))
    p.start()
    p.join(timeout_s)
    if p.is_alive():
        p.terminate()
        p.join(5)
        if p.is_alive():
            p.kill()
        return "TIMEOUT", None, None, None
    try:
        (freq, stats), elapsed_ms = q.get_nowait()
    except Exception:
        return "TIMEOUT", None, None, None
    tc = sum(stats.get("candidates_per_level", {}).values()) if isinstance(stats, dict) else None
    md = (
        max(stats.get("frequent_per_level", {0: 0}).keys())
        if isinstance(stats, dict) and "frequent_per_level" in stats
        else None
    )
    return len(freq), tc, md, elapsed_ms


def run_simple_with_stats(fn, transactions, sigma):
    """Run with return_stats=True. No timeout (used for fast existing configs)."""
    t0 = time.perf_counter()
    result, stats = fn(transactions, sigma, return_stats=True)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    tc = sum(stats.get("candidates_per_level", {}).values())
    md = max(stats.get("frequent_per_level", {0: 0}).keys()) if stats.get("frequent_per_level") else 0
    return len(result), tc, md, elapsed_ms


def main():
    proj = Path(__file__).parent.parent
    cand_path = proj / "results" / "candidates.csv"
    res_path = proj / "results" / "results.csv"

    transactions_cache: dict[str, list] = {}
    stats_cache: dict[str, dict] = {}

    def load(ds: str):
        if ds not in transactions_cache:
            t, items = load_transactions(DATASET_PATHS[ds])
            transactions_cache[ds] = t
            stats_cache[ds] = dataset_stats(t, items)
        return transactions_cache[ds], stats_cache[ds]

    cand_path.parent.mkdir(parents=True, exist_ok=True)

    with cand_path.open("w", newline="", encoding="utf-8") as f:
        cw = csv.writer(f)
        cw.writerow(["dataset", "algorithm", "min_support", "total_candidates", "max_depth", "elapsed_ms"])

        # ---- Phase 1: existing configs - candidate counts only for Apriori/Apriori-TR ----
        for ds, sigma in EXISTING_CONFIGS:
            print(f"\n=== {ds} sigma={sigma:.2f} (existing) ===")
            txs, _ = load(ds)
            for algo_name, fn in ALGOS_HORIZONTAL:
                try:
                    nf, tc, md, ms = run_simple_with_stats(fn, txs, sigma)
                    print(f"  {algo_name:12s}  candidates={tc:>10}  depth={md}  ({ms / 1000:.1f}s)  freq={nf}")
                    cw.writerow([ds, algo_name, sigma, tc, md, f"{ms:.2f}"])
                    f.flush()
                except Exception as e:
                    print(f"  {algo_name:12s}  ERROR: {e}")
                    cw.writerow([ds, algo_name, sigma, "ERR", "ERR", "ERR"])
                    f.flush()

        # ---- Phase 2: NEW Connect 85/90 configs - full benchmark for all 4 algos ----
        with res_path.open("a", newline="", encoding="utf-8") as rf:
            rw = csv.writer(rf)
            ds = "connect"
            txs, stats = load(ds)
            for sigma in NEW_CONNECT:
                print(f"\n=== {ds} sigma={sigma:.2f} (NEW) ===")
                for algo_name, fn in ALGOS_ALL:
                    # use timeout only for slow horizontal algorithms
                    if algo_name in ("Apriori", "Apriori-TR"):
                        nf, tc, md, ms = run_with_timeout(fn, txs, sigma, TIMEOUT_S)
                        if nf == "TIMEOUT":
                            print(f"  {algo_name:12s}  TIMEOUT after {TIMEOUT_S}s")
                            cw.writerow([ds, algo_name, sigma, "TIMEOUT", "TIMEOUT", "TIMEOUT"])
                            rw.writerow([
                                ds, stats["num_transactions"], stats["num_items"], f"{stats['density']:.4f}",
                                algo_name, sigma, "TIMEOUT", "TIMEOUT", "TIMEOUT", "TIMEOUT", "TIMEOUT",
                            ])
                            rf.flush(); f.flush()
                            continue
                    else:
                        nf, tc, md, ms = run_simple_with_stats(fn, txs, sigma)

                    print(f"  {algo_name:12s}  time={ms / 1000:.2f}s  freq={nf}  candidates={tc}")
                    cw.writerow([ds, algo_name, sigma, tc if tc is not None else "N/A", md if md is not None else "N/A", f"{ms:.2f}"])
                    rw.writerow([
                        ds, stats["num_transactions"], stats["num_items"], f"{stats['density']:.4f}",
                        algo_name, sigma,
                        f"{ms:.2f}", f"{ms:.2f}", f"{ms:.2f}",
                        "N/A", nf,
                    ])
                    rf.flush(); f.flush()

    print(f"\nCandidates written to: {cand_path}")
    print(f"New Connect results appended to: {res_path}")


if __name__ == "__main__":
    main()
