"""Generate matplotlib figures from results.csv for the report."""
from __future__ import annotations
import sys
import os
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")


COLORS = {
    "Apriori":    "#cc4444",
    "Apriori-TR": "#cc7744",
    "dEclat":     "#3366cc",
    "BV-dEclat":  "#22aa66",
}
MARKERS = {"Apriori": "o", "Apriori-TR": "s", "dEclat": "^", "BV-dEclat": "D"}


def scalability_plot(df: pd.DataFrame, dataset: str, out_path: Path) -> None:
    sub = df[df["dataset"] == dataset].copy()
    if sub.empty:
        return
    fig, ax = plt.subplots(figsize=(5.4, 3.6))
    for algo in ["Apriori", "Apriori-TR", "dEclat", "BV-dEclat"]:
        ss = sub[sub["algorithm"] == algo].sort_values("min_support")
        if ss.empty:
            continue
        ax.plot(
            ss["min_support"] * 100, ss["avg_time_ms"],
            label=algo, color=COLORS[algo], marker=MARKERS[algo],
            linewidth=1.6, markersize=5,
        )
    ax.set_yscale("log")
    ax.set_xlabel("Minimum support (%)")
    ax.set_ylabel("Runtime (ms, log scale)")
    ax.set_title(f"Scalability on {dataset.capitalize()}")
    ax.grid(True, which="both", linestyle=":", alpha=0.5)
    ax.legend(loc="best", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def speedup_bar_plot(df: pd.DataFrame, out_path: Path) -> None:
    """Bar chart: avg speedup vs Apriori baseline per (dataset, algorithm)."""
    datasets = sorted(df["dataset"].unique())
    algos = ["Apriori-TR", "dEclat", "BV-dEclat"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    import numpy as np
    width = 0.25
    xs = np.arange(len(datasets))
    for i, algo in enumerate(algos):
        speedups = []
        for ds in datasets:
            sub = df[df["dataset"] == ds]
            base = sub[sub["algorithm"] == "Apriori"][["min_support", "avg_time_ms"]].set_index("min_support")
            cur = sub[sub["algorithm"] == algo][["min_support", "avg_time_ms"]].set_index("min_support")
            common = base.index.intersection(cur.index)
            if len(common) == 0:
                speedups.append(0)
            else:
                ratios = base.loc[common, "avg_time_ms"] / cur.loc[common, "avg_time_ms"]
                speedups.append(ratios.mean())
        ax.bar(xs + (i - 1) * width, speedups, width, label=algo, color=COLORS[algo])
    ax.set_xticks(xs)
    ax.set_xticklabels([d.capitalize() for d in datasets])
    ax.set_ylabel(r"Average speedup over Apriori ($\times$)")
    ax.set_title("Average Speedup vs Apriori Baseline")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def memory_plot(df: pd.DataFrame, out_path: Path) -> None:
    datasets = sorted(df["dataset"].unique())
    algos = ["Apriori", "Apriori-TR", "dEclat", "BV-dEclat"]
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    import numpy as np
    width = 0.20
    xs = np.arange(len(datasets))
    for i, algo in enumerate(algos):
        mems = []
        for ds in datasets:
            sub = df[(df["dataset"] == ds) & (df["algorithm"] == algo)]
            mems.append(sub["peak_mem_mb"].mean() if len(sub) else 0)
        ax.bar(xs + (i - 1.5) * width, mems, width, label=algo, color=COLORS[algo])
    ax.set_xticks(xs)
    ax.set_xticklabels([d.capitalize() for d in datasets])
    ax.set_ylabel("Peak memory (MB)")
    ax.set_title("Peak Memory Consumption")
    ax.grid(True, axis="y", linestyle=":", alpha=0.5)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {out_path}")


def main():
    proj = Path(__file__).parent.parent
    csv_path = proj / "results" / "results.csv"
    out_dir = proj / "results" / "plots"
    out_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(csv_path)
    # filter out error / timeout / N/A rows so numeric columns parse cleanly
    bad = {"ERR", "TIMEOUT", "N/A", "---"}
    df = df[~df["avg_time_ms"].astype(str).isin(bad)].copy()
    df["avg_time_ms"] = df["avg_time_ms"].astype(float)
    df["min_support"] = df["min_support"].astype(float)
    # peak_mem_mb may carry "N/A" for stats-only runs; coerce to NaN
    df["peak_mem_mb"] = pd.to_numeric(df["peak_mem_mb"], errors="coerce")

    for ds in df["dataset"].unique():
        scalability_plot(df, ds, out_dir / f"scalability_{ds}.png")
    speedup_bar_plot(df, out_dir / "speedup_summary.png")
    memory_plot(df, out_dir / "memory_comparison.png")


if __name__ == "__main__":
    main()
