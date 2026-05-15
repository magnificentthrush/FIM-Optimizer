"""All frequent itemset mining algorithms in one module, plus comparison helpers."""
from __future__ import annotations

import math
from itertools import combinations
from typing import List, Dict, Tuple, Set

try:
    import numpy as np
except ModuleNotFoundError:
    np = None


def apriori(
    transactions: List[frozenset],
    min_support: float,
    return_stats: bool = False,
) -> Dict[frozenset, int] | Tuple[Dict[frozenset, int], dict]:
    """Classical Apriori (Agrawal & Srikant 1994).

    Mine all frequent itemsets with support >= min_support * |D|.

    Parameters
    ----------
    transactions : list of frozenset[int]
    min_support : float in (0, 1]
    return_stats : if True, also return diagnostics (candidates per level, etc.)
    """
    n = len(transactions)
    # ceiling with epsilon to handle floating-point imprecision (matches mlxtend semantics)
    min_count = math.ceil(min_support * n - 1e-9)

    # ---- Level 1: count individual items ----
    item_count: Dict[int, int] = {}
    for tx in transactions:
        for item in tx:
            item_count[item] = item_count.get(item, 0) + 1

    L1: Dict[frozenset, int] = {
        frozenset([i]): c for i, c in item_count.items() if c >= min_count
    }

    frequent: Dict[frozenset, int] = dict(L1)
    stats = {
        "candidates_per_level": {1: len(item_count)},
        "frequent_per_level": {1: len(L1)},
    }

    Lk = L1
    k = 2
    while Lk:
        Ck = _apriori_gen(list(Lk.keys()), k)
        stats["candidates_per_level"][k] = len(Ck)
        if not Ck:
            break

        # Support counting: full DB scan
        counts: Dict[frozenset, int] = {c: 0 for c in Ck}
        for tx in transactions:
            if len(tx) < k:
                continue
            # check each candidate against this transaction
            for c in Ck:
                if c.issubset(tx):
                    counts[c] += 1

        Lk = {c: cnt for c, cnt in counts.items() if cnt >= min_count}
        stats["frequent_per_level"][k] = len(Lk)
        frequent.update(Lk)
        k += 1

    if return_stats:
        return frequent, stats
    return frequent


def apriori_tr(
    transactions: List[frozenset],
    min_support: float,
    return_stats: bool = False,
) -> Dict[frozenset, int] | Tuple[Dict[frozenset, int], dict]:
    """Apriori with Transaction Reduction (DHP-inspired)."""
    n = len(transactions)
    min_count = math.ceil(min_support * n - 1e-9)

    # Level 1
    item_count: Dict[int, int] = {}
    for tx in transactions:
        for item in tx:
            item_count[item] = item_count.get(item, 0) + 1

    L1: Dict[frozenset, int] = {
        frozenset([i]): c for i, c in item_count.items() if c >= min_count
    }
    frequent: Dict[frozenset, int] = dict(L1)
    stats = {
        "candidates_per_level": {1: len(item_count)},
        "frequent_per_level": {1: len(L1)},
        "db_size_per_level": {1: n},
    }

    # First reduction: drop infrequent items from every transaction; drop empty ones.
    frequent_items = {next(iter(s)) for s in L1.keys()}
    reduced_db: List[frozenset] = []
    for tx in transactions:
        kept = tx & frequent_items
        if len(kept) >= 2:  # need at least 2 items to contribute to F_2
            reduced_db.append(kept)

    Lk = L1
    k = 2
    while Lk:
        Ck = _apriori_gen(list(Lk.keys()), k)
        stats["candidates_per_level"][k] = len(Ck)
        if not Ck:
            break

        counts: Dict[frozenset, int] = {c: 0 for c in Ck}
        for tx in reduced_db:
            if len(tx) < k:
                continue
            for c in Ck:
                if c.issubset(tx):
                    counts[c] += 1

        Lk = {c: cnt for c, cnt in counts.items() if cnt >= min_count}
        stats["frequent_per_level"][k] = len(Lk)
        frequent.update(Lk)

        # Transaction Reduction step: items now-useful = union of items in F_k
        items_in_Lk: Set[int] = set()
        for itemset in Lk:
            items_in_Lk.update(itemset)
        if not items_in_Lk:
            break

        # Rebuild a smaller database
        new_db: List[frozenset] = []
        min_len_needed = k + 1
        for tx in reduced_db:
            kept = tx & items_in_Lk
            if len(kept) >= min_len_needed:
                new_db.append(kept)
        reduced_db = new_db
        stats["db_size_per_level"][k] = len(reduced_db)

        k += 1

    if return_stats:
        return frequent, stats
    return frequent


def declat(
    transactions: List[frozenset],
    min_support: float,
    return_stats: bool = False,
) -> Dict[frozenset, int] | Tuple[Dict[frozenset, int], dict]:
    """dEclat with diffsets (Zaki & Gouda 2003)."""
    n = len(transactions)
    min_count = math.ceil(min_support * n - 1e-9)

    # ---- Phase 1: Build tidsets for each item ----
    tidsets: Dict[int, Set[int]] = {}
    for tid, tx in enumerate(transactions):
        for item in tx:
            tidsets.setdefault(item, set()).add(tid)

    # Filter frequent 1-items
    L1_items: List[Tuple[int, Set[int]]] = sorted(
        ((item, tl) for item, tl in tidsets.items() if len(tl) >= min_count),
        key=lambda kv: len(kv[1]),  # ascending: smallest tidset first for cache locality
    )

    frequent: Dict[frozenset, int] = {
        frozenset([item]): len(tl) for item, tl in L1_items
    }
    stats = {"max_depth": 1, "intersections": 0}

    # ---- Phase 2 & 3: Recursive DFS with diffsets ----
    # For level >= 2 children we switch to diffsets.
    # Each frame: prefix P, support(P), and list of (item_i, diffset_or_tidset_i)
    # along with a flag indicating whether the second element is a tidset (level 1) or diffset.

    # Initial call: items are at level 1 (tidsets). After joining two level-1 items
    # we produce diffsets for level 2 and beyond.
    _declat_dfs(
        prefix=frozenset(),
        prefix_support=n,  # support of empty prefix = |D|
        items=[(item, tl, True) for item, tl in L1_items],  # True = tidset
        min_count=min_count,
        frequent=frequent,
        stats=stats,
    )

    if return_stats:
        return frequent, stats
    return frequent


def declat_bv(
    transactions: List[frozenset],
    min_support: float,
    return_stats: bool = False,
) -> Dict[frozenset, int] | Tuple[Dict[frozenset, int], dict]:
    """dEclat with NumPy bit-vector diffsets (Optimization 2)."""
    if np is None:
        raise ModuleNotFoundError("numpy is required for declat_bv")

    n = len(transactions)
    min_count = math.ceil(min_support * n - 1e-9)

    # ---- Phase 1: build tidsets as numpy bool arrays ----
    item_tidsets_bool: Dict[int, np.ndarray] = {}
    for tid, tx in enumerate(transactions):
        for item in tx:
            arr = item_tidsets_bool.get(item)
            if arr is None:
                arr = np.zeros(n, dtype=bool)
                item_tidsets_bool[item] = arr
            arr[tid] = True

    # Filter frequent 1-items and compute their supports
    L1_items: List[Tuple[int, np.ndarray, int]] = []
    for item, bv in item_tidsets_bool.items():
        s = int(np.count_nonzero(bv))
        if s >= min_count:
            L1_items.append((item, bv, s))
    # sort by support ascending: smaller bv first => earlier pruning chains
    L1_items.sort(key=lambda t: t[2])

    frequent: Dict[frozenset, int] = {
        frozenset([item]): s for item, _bv, s in L1_items
    }
    stats = {"max_depth": 1, "intersections": 0}

    # Recursive DFS. At level 1 we hold bit-vector tidsets; from level 2 we hold
    # bit-vector diffsets.
    initial_items: List[Tuple[int, np.ndarray, bool]] = [
        (item, bv, True) for item, bv, _s in L1_items
    ]
    _declat_bv_dfs(
        prefix=frozenset(),
        prefix_support=n,
        items=initial_items,
        min_count=min_count,
        frequent=frequent,
        stats=stats,
    )

    if return_stats:
        return frequent, stats
    return frequent


def _apriori_gen(prev_frequent: List[frozenset], k: int) -> List[frozenset]:
    """Generate candidate k-itemsets from frequent (k-1)-itemsets.

    Join step: combine two (k-1)-itemsets sharing the first k-2 items.
    Prune step: any (k-1)-subset must be frequent (anti-monotonicity).
    """
    prev_set = set(prev_frequent)
    candidates: List[frozenset] = []
    # Sort itemsets lexicographically so prefix-equal pairs are contiguous,
    # enabling the early-termination break below.
    sorted_prev = sorted([sorted(s) for s in prev_frequent])

    n = len(sorted_prev)
    for i in range(n):
        a = sorted_prev[i]
        a_prefix = a[:-1]
        for j in range(i + 1, n):
            b = sorted_prev[j]
            if b[:-1] != a_prefix:
                break  # all later items have a different prefix
            if a[-1] < b[-1]:
                cand = frozenset(a + [b[-1]])
                if len(cand) != k:
                    continue
                # prune: every (k-1)-subset must be frequent
                if all(frozenset(sub) in prev_set for sub in combinations(cand, k - 1)):
                    candidates.append(cand)
    return candidates


def _declat_dfs(
    prefix: frozenset,
    prefix_support: int,
    items: List[Tuple[int, Set[int], bool]],
    min_count: int,
    frequent: Dict[frozenset, int],
    stats: dict,
) -> None:
    """Recursive depth-first traversal over the prefix tree.

    items is a list of (item_i, set_i, is_tidset) - the equivalence class.
    """
    m = len(items)
    for i in range(m):
        item_i, set_i, is_tidset_i = items[i]
        if is_tidset_i:
            support_i = len(set_i)
        else:
            support_i = prefix_support - len(set_i)

        if support_i < min_count:
            continue

        new_prefix = prefix | {item_i}
        if len(new_prefix) > 1:
            frequent[new_prefix] = support_i

        # build the equivalence class of {prefix ∪ {item_i}}
        children: List[Tuple[int, Set[int], bool]] = []
        for j in range(i + 1, m):
            item_j, set_j, is_tidset_j = items[j]
            stats["intersections"] += 1
            # Diffset rule depends on representation
            if is_tidset_i and is_tidset_j:
                # both are tidsets -> diffset(P∪{i,j}) = TL(P∪{i}) \ TL(P∪{j})
                new_diff = set_i - set_j
                support_ij = len(set_i) - len(new_diff)
            elif (not is_tidset_i) and (not is_tidset_j):
                # both are diffsets of (P∪{i}) and (P∪{j}) -> d(P∪{i,j}) = d(P∪{j}) \ d(P∪{i})
                new_diff = set_j - set_i
                support_ij = support_i - len(new_diff)
            else:
                # mixed shouldn't happen in this design; fall back to recompute
                new_diff = set_i - set_j if is_tidset_i else set_j - set_i
                support_ij = support_i - len(new_diff)

            if support_ij >= min_count:
                children.append((item_j, new_diff, False))  # diffset from now on

        if children:
            stats["max_depth"] = max(stats["max_depth"], len(new_prefix) + 1)
            # Recurse: pass support_i as new prefix support
            _declat_dfs(
                prefix=new_prefix,
                prefix_support=support_i,
                items=children,
                min_count=min_count,
                frequent=frequent,
                stats=stats,
            )


def _declat_bv_dfs(
    prefix: frozenset,
    prefix_support: int,
    items: List[Tuple[int, "np.ndarray", bool]],
    min_count: int,
    frequent: Dict[frozenset, int],
    stats: dict,
) -> None:
    if np is None:
        raise ModuleNotFoundError("numpy is required for declat_bv")

    m = len(items)
    for i in range(m):
        item_i, bv_i, is_tidset_i = items[i]
        if is_tidset_i:
            support_i = int(np.count_nonzero(bv_i))
        else:
            support_i = prefix_support - int(np.count_nonzero(bv_i))

        if support_i < min_count:
            continue

        new_prefix = prefix | {item_i}
        if len(new_prefix) > 1:
            frequent[new_prefix] = support_i

        children: List[Tuple[int, "np.ndarray", bool]] = []
        for j in range(i + 1, m):
            item_j, bv_j, is_tidset_j = items[j]
            stats["intersections"] += 1
            if is_tidset_i and is_tidset_j:
                # diffset({i,j}) = TL(i) AND NOT TL(j)
                new_diff = bv_i & ~bv_j
                diff_size = int(np.count_nonzero(new_diff))
                support_ij = int(np.count_nonzero(bv_i)) - diff_size
            else:
                # both diffsets: d({prefix,i,j}) = d({prefix,j}) AND NOT d({prefix,i})
                new_diff = bv_j & ~bv_i
                diff_size = int(np.count_nonzero(new_diff))
                support_ij = support_i - diff_size

            if support_ij >= min_count:
                children.append((item_j, new_diff, False))

        if children:
            stats["max_depth"] = max(stats["max_depth"], len(new_prefix) + 1)
            _declat_bv_dfs(
                prefix=new_prefix,
                prefix_support=support_i,
                items=children,
                min_count=min_count,
                frequent=frequent,
                stats=stats,
            )


ALGORITHMS = [
    ("Apriori", apriori),
    ("Apriori-TR", apriori_tr),
    ("dEclat", declat),
    ("BV-dEclat", declat_bv),
]


def compare_algorithms(
    transactions: List[frozenset],
    min_support: float,
    runs: int = 1,
    verify: bool = True,
) -> Tuple[List[dict], str | None]:
    if runs < 1:
        raise ValueError("runs must be >= 1")

    from utils.metrics import measure_avg

    results: List[dict] = []
    reference_keys: Set[frozenset] | None = None
    reference_name: str | None = None

    for name, fn in ALGORITHMS:
        m = measure_avg(fn, runs, transactions, min_support)
        frequent = m["result"]
        entry = {
            "algorithm": name,
            "avg_time_ms": m["avg_time_ms"],
            "median_time_ms": m["median_time_ms"],
            "min_time_ms": m["min_time_ms"],
            "peak_mem_mb": m["peak_mem_mb"],
            "n_frequent": len(frequent),
        }

        if verify:
            if reference_keys is None:
                reference_keys = set(frequent.keys())
                reference_name = name
                entry["matches_reference"] = True
                entry["missing"] = 0
                entry["extra"] = 0
            else:
                keys = set(frequent.keys())
                missing = reference_keys - keys
                extra = keys - reference_keys
                entry["missing"] = len(missing)
                entry["extra"] = len(extra)
                entry["matches_reference"] = len(missing) == 0 and len(extra) == 0

        results.append(entry)

    return results, reference_name


def print_comparison(results: List[dict], reference_name: str | None = None) -> None:
    if not results:
        print("No comparison results.")
        return

    if reference_name:
        print(f"Reference algorithm: {reference_name}")

    header = (
        f"{'Algorithm':12s} {'avg_ms':>10} {'median_ms':>10} {'min_ms':>9} "
        f"{'peak_mb':>9} {'freq':>8} {'match':>9}"
    )
    print(header)
    print("-" * len(header))

    for r in results:
        match = "NA"
        if "matches_reference" in r:
            match = "OK" if r["matches_reference"] else f"-{r['missing']}/+{r['extra']}"
        print(
            f"{r['algorithm']:<12s} "
            f"{r['avg_time_ms']:10.2f} "
            f"{r['median_time_ms']:10.2f} "
            f"{r['min_time_ms']:9.2f} "
            f"{r['peak_mem_mb']:9.2f} "
            f"{r['n_frequent']:8d} "
            f"{match:>9s}"
        )


def main() -> int:
    import argparse
    import os
    import sys

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    from utils.data_loader import load_transactions, dataset_stats, DATASET_PATHS

    ap = argparse.ArgumentParser(description="Compare frequent itemset algorithms.")
    ap.add_argument("--dataset", choices=sorted(DATASET_PATHS.keys()), default="chess")
    ap.add_argument("--path", type=str, help="Path to a FIMI .dat file (overrides --dataset)")
    ap.add_argument("--min-support", type=float, default=0.70)
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--no-verify", action="store_true", help="Skip equality checks vs reference")
    args = ap.parse_args()

    path = args.path or DATASET_PATHS[args.dataset]
    transactions, items = load_transactions(path)
    stats = dataset_stats(transactions, items)
    print(
        f"|D|={stats['num_transactions']}  |I|={stats['num_items']}  "
        f"avg_len={stats['avg_length']:.2f}  density={stats['density']:.3f}"
    )
    print(f"min_support={args.min_support:.2f}, runs={args.runs}\n")

    results, reference_name = compare_algorithms(
        transactions,
        args.min_support,
        runs=args.runs,
        verify=not args.no_verify,
    )
    print_comparison(results, reference_name)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
