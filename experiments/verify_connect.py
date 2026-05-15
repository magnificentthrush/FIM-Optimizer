"""Debug dEclat discrepancy on connect at 99% (smallest, easiest to inspect)."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.data_loader import load_transactions, DATASET_PATHS
from algorithms.fim import apriori, declat

t, _ = load_transactions(DATASET_PATHS["connect"])
print(f"|D|={len(t)}")
a = apriori(t, 0.99)
d = declat(t, 0.99)
print(f"Apriori: {len(a)} frequent")
print(f"dEclat:  {len(d)} frequent")
extra = set(d.keys()) - set(a.keys())
missing = set(a.keys()) - set(d.keys())
print(f"In dEclat but NOT Apriori: {len(extra)}")
print(f"In Apriori but NOT dEclat: {len(missing)}")
if extra:
    for x in list(extra)[:5]:
        print(f"  extra: {sorted(x)} support_dEclat={d[x]}")
        # recount manually
        actual = sum(1 for tx in t if x.issubset(tx))
        print(f"         actual support: {actual}, min_count = ceil(0.99*{len(t)})")
        import math
        mc = math.ceil(0.99 * len(t) - 1e-9)
        print(f"         min_count: {mc}, actual >= min_count? {actual >= mc}")
if missing:
    for x in list(missing)[:5]:
        print(f"  missing: {sorted(x)} support_Apriori={a[x]}")
