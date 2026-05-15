"""Verify all four algorithms agree on multiple (dataset, sigma) combinations.

Faster than running mlxtend on every config (mlxtend is slow on large datasets).
Cross-validates the four implementations against each other.
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_transactions, DATASET_PATHS
from algorithms.fim import apriori, apriori_tr, declat, declat_bv


CASES = [
    ("chess", 0.80),
    ("chess", 0.90),
    ("connect", 0.97),
    ("connect", 0.99),
]


def main():
    ok = True
    for dataset, sigma in CASES:
        t, _ = load_transactions(DATASET_PATHS[dataset])
        a = apriori(t, sigma)
        atr = apriori_tr(t, sigma)
        d = declat(t, sigma)
        dbv = declat_bv(t, sigma)
        counts = (len(a), len(atr), len(d), len(dbv))
        agree = len(set(counts)) == 1
        # Also compare set equality, not just count
        sets_equal = (set(a.keys()) == set(atr.keys()) == set(d.keys()) == set(dbv.keys()))
        flag = "OK" if (agree and sets_equal) else "FAIL"
        print(f"[{flag}] {dataset:9s} sigma={sigma:.2f}  Apriori={counts[0]}  Apriori-TR={counts[1]}  dEclat={counts[2]}  BV-dEclat={counts[3]}")
        if not (agree and sets_equal):
            ok = False
    print("\nAll consistent." if ok else "\nMISMATCH DETECTED.")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
