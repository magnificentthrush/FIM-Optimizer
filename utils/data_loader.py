"""Dataset loader for FIMI .dat files.

Each line is a space-separated list of integer item IDs representing one transaction.
"""
from __future__ import annotations
from pathlib import Path
from typing import List, Set, Tuple


def load_transactions(path: str | Path) -> Tuple[List[frozenset], Set[int]]:
    """Load a FIMI-format .dat file.

    Returns
    -------
    transactions : list of frozenset[int]
    items : set[int] - the universe of items appearing in the database
    """
    path = Path(path)
    transactions: List[frozenset] = []
    items: Set[int] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            tokens = line.split()
            tx = frozenset(int(t) for t in tokens)
            transactions.append(tx)
            items.update(tx)
    return transactions, items


def dataset_stats(transactions: List[frozenset], items: Set[int]) -> dict:
    n = len(transactions)
    total_items = sum(len(t) for t in transactions)
    avg_len = total_items / n if n else 0.0
    return {
        "num_transactions": n,
        "num_items": len(items),
        "avg_length": avg_len,
        "density": avg_len / len(items) if items else 0.0,
    }


DATASET_DIR = Path(__file__).resolve().parent.parent / "datasets"

DATASET_PATHS = {
    "chess": DATASET_DIR / "chess.dat",
    "connect": DATASET_DIR / "connect.dat",
    "accidents": DATASET_DIR / "accidents.dat",
}
