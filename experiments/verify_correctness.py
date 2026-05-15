"""Cross-validate all four implementations against mlxtend's Apriori.

Critical sanity check: the instructor knows the exact frequent itemset counts for these
datasets. Every algorithm we implement MUST produce the same set of frequent itemsets.
"""
from __future__ import annotations
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pathlib import Path
import pandas as pd
from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori as mlxtend_apriori

from utils.data_loader import load_transactions, DATASET_PATHS
from algorithms.fim import apriori, apriori_tr, declat, declat_bv


def to_frozenset_dict(mlxtend_df) -> dict:
    """Convert mlxtend output (DataFrame with 'itemsets' and 'support') to our format."""
    out = {}
    n_tx = mlxtend_df.attrs.get("n_tx", None)
    for _, row in mlxtend_df.iterrows():
        items = frozenset(row["itemsets"])
        sup_count = round(row["support"] * n_tx) if n_tx else None
        out[items] = sup_count
    return out


def mlxtend_run(transactions, min_support):
    te = TransactionEncoder()
    arr = te.fit([list(t) for t in transactions]).transform([list(t) for t in transactions])
    df = pd.DataFrame(arr, columns=te.columns_)
    result = mlxtend_apriori(df, min_support=min_support, use_colnames=True)
    result.attrs["n_tx"] = len(transactions)
    return to_frozenset_dict(result)


def compare(name: str, mine: dict, theirs: dict) -> bool:
    mine_keys = set(mine.keys())
    theirs_keys = set(theirs.keys())
    missing = theirs_keys - mine_keys
    extra = mine_keys - theirs_keys
    if not missing and not extra:
        print(f"  [OK]    {name}: {len(mine)} frequent itemsets (matches mlxtend)")
        return True
    print(f"  [FAIL]  {name}: missing={len(missing)} extra={len(extra)} (mine={len(mine)} theirs={len(theirs)})")
    if missing:
        print(f"          example missing: {next(iter(missing))}")
    if extra:
        print(f"          example extra:   {next(iter(extra))}")
    return False


def main():
    # Use chess at 70% support: small enough to be fast, dense enough to be meaningful.
    dataset = "chess"
    min_support = 0.70
    print(f"\nLoading {dataset} dataset...")
    transactions, items = load_transactions(DATASET_PATHS[dataset])
    print(f"  |D| = {len(transactions)}, |I| = {len(items)}")
    print(f"\nRunning mlxtend reference at min_support={min_support}...")
    ref = mlxtend_run(transactions, min_support)
    print(f"  mlxtend found {len(ref)} frequent itemsets.\n")

    print("Comparing implementations:")
    ok_all = True
    for name, fn in [
        ("apriori   ", apriori),
        ("apriori_tr", apriori_tr),
        ("declat    ", declat),
        ("declat_bv ", declat_bv),
    ]:
        mine = fn(transactions, min_support)
        ok_all &= compare(name, mine, ref)

    print("\nAll implementations match mlxtend." if ok_all else "\nSOME implementations DISAGREE with mlxtend!")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
