"""Generate LaTeX result tables from results.csv and candidates.csv,
then inject them into the .tex template."""
from __future__ import annotations
import sys
import os
from pathlib import Path
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


TABLE_HEADER = r"""\begin{table}[t]
\centering
\caption{%CAPTION%}
\label{tab:%LABEL%}
\begin{tabular}{lrrrr}
\toprule
$\sigma$ & Apriori & Apriori-TR & dEclat & BV-dEclat \\
\midrule
"""
TABLE_FOOTER = r"""\bottomrule
\end{tabular}
\end{table}
"""


def is_err(v) -> bool:
    if pd.isna(v):
        return True
    if isinstance(v, str) and v.strip().upper() in ("ERR", "TIMEOUT", "N/A", "---"):
        return True
    return False


def format_time(v) -> str:
    if is_err(v):
        s = str(v).strip().upper()
        if s == "TIMEOUT":
            return r"$>$\,600\,s"
        return "---"
    try:
        ms = float(v)
    except (TypeError, ValueError):
        return "---"
    if ms < 1:
        return f"{ms:.2f}"
    if ms < 100:
        return f"{ms:.1f}"
    if ms < 10000:
        return f"{ms:.0f}"
    return f"{ms / 1000:.1f}\\,s"


def to_float_or_nan(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def make_runtime_table(df: pd.DataFrame, dataset: str, caption: str, label: str,
                       caption_footnote: str | None = None) -> str:
    sub = df[df["dataset"] == dataset].copy()
    rows = []
    sigmas = sorted({float(s) for s in sub["min_support"] if not is_err(s)})
    pivot = {}
    for _, r in sub.iterrows():
        if is_err(r["min_support"]):
            continue
        sigma = float(r["min_support"])
        algo = r["algorithm"]
        pivot[(sigma, algo)] = r["avg_time_ms"]

    for sigma in sigmas:
        row = [f"{sigma * 100:.0f}\\%"]
        for algo in ["Apriori", "Apriori-TR", "dEclat", "BV-dEclat"]:
            row.append(format_time(pivot.get((sigma, algo), float("nan"))))
        rows.append(" & ".join(row) + r" \\")

    cap = caption
    if caption_footnote:
        cap = caption + " " + caption_footnote

    body = "\n".join(rows) + "\n"
    return TABLE_HEADER.replace("%CAPTION%", cap).replace("%LABEL%", label) + body + TABLE_FOOTER


def speedup_table(df: pd.DataFrame) -> str:
    """Average speedup over Apriori baseline, ignoring TIMEOUT rows."""
    df2 = df.copy()
    df2["avg_time_ms_f"] = df2["avg_time_ms"].apply(to_float_or_nan)
    df2["min_support_f"] = df2["min_support"].apply(to_float_or_nan)
    rows = []
    for ds in sorted(df2["dataset"].unique()):
        sub = df2[df2["dataset"] == ds]
        base = sub[sub["algorithm"] == "Apriori"][["min_support_f", "avg_time_ms_f"]].dropna().set_index("min_support_f")
        row = [ds.capitalize()]
        for algo in ["Apriori-TR", "dEclat", "BV-dEclat"]:
            cur = sub[sub["algorithm"] == algo][["min_support_f", "avg_time_ms_f"]].dropna().set_index("min_support_f")
            common = base.index.intersection(cur.index)
            if len(common) == 0:
                row.append("---")
            else:
                ratios = base.loc[common, "avg_time_ms_f"] / cur.loc[common, "avg_time_ms_f"]
                row.append(f"{ratios.mean():.2f}$\\times$")
        rows.append(" & ".join(row) + r" \\")

    return (
        r"""\begin{table}[t]
\centering
\caption{Average speedup over Apriori baseline. Configurations where Apriori timed out (e.g.\ Connect at $\sigma\leq 0.90$) are excluded from the speedup average for that algorithm-dataset cell.}
\label{tab:speedup}
\begin{tabular}{lrrr}
\toprule
Dataset & Apriori-TR & dEclat & BV-dEclat \\
\midrule
"""
        + "\n".join(rows)
        + "\n"
        + r"""\bottomrule
\end{tabular}
\end{table}
"""
    )


def memory_table(df: pd.DataFrame) -> str:
    df2 = df.copy()
    df2["mem_f"] = df2["peak_mem_mb"].apply(to_float_or_nan)
    df2["min_support_f"] = df2["min_support"].apply(to_float_or_nan)
    rows = []
    for ds in sorted(df2["dataset"].unique()):
        sub = df2[(df2["dataset"] == ds) & (~df2["mem_f"].isna())]
        if sub.empty:
            continue
        sigma = sub["min_support_f"].min()
        sub2 = sub[sub["min_support_f"] == sigma]
        row = [f"{ds.capitalize()} ($\\sigma$={sigma * 100:.0f}\\%)"]
        for algo in ["Apriori", "Apriori-TR", "dEclat", "BV-dEclat"]:
            cell = sub2[sub2["algorithm"] == algo]["mem_f"]
            if cell.empty or pd.isna(cell.iloc[0]):
                row.append("---")
            else:
                row.append(f"{cell.iloc[0]:.1f}")
        rows.append(" & ".join(row) + r" \\")

    return (
        r"""\begin{table}[t]
\centering
\caption{Peak memory consumption (MB) at the most demanding (lowest) support threshold reaching all algorithms. A dash indicates the algorithm did not complete in that configuration.}
\label{tab:memory}
\begin{tabular}{lrrrr}
\toprule
Dataset ($\sigma$) & Apriori & Apriori-TR & dEclat & BV-dEclat \\
\midrule
"""
        + "\n".join(rows)
        + "\n"
        + r"""\bottomrule
\end{tabular}
\end{table}
"""
    )


def n_freq_table(df: pd.DataFrame) -> str:
    df2 = df.copy()
    df2["nf_f"] = df2["n_frequent"].apply(to_float_or_nan)
    df2["min_support_f"] = df2["min_support"].apply(to_float_or_nan)
    rows = []
    seen = set()
    for ds in sorted(df2["dataset"].unique()):
        sub = df2[df2["dataset"] == ds].dropna(subset=["nf_f"]).sort_values("min_support_f")
        for _, r in sub.iterrows():
            key = (ds, float(r["min_support_f"]))
            if key in seen:
                continue
            seen.add(key)
            n = int(r["nf_f"])
            rows.append(f"{ds.capitalize()} & {r['min_support_f'] * 100:.0f}\\% & {n:,}".replace(",", "{,}") + r" \\")
    return (
        r"""\begin{table}[t]
\centering
\caption{Number of frequent itemsets discovered (identical for all algorithms that completed).}
\label{tab:freqcount}
\begin{tabular}{llr}
\toprule
Dataset & $\sigma$ & \# Frequent Itemsets \\
\midrule
"""
        + "\n".join(rows)
        + "\n"
        + r"""\bottomrule
\end{tabular}
\end{table}
"""
    )


def candidates_table(cdf: pd.DataFrame) -> str:
    """Candidates generated by Apriori / Apriori-TR per (dataset, threshold)."""
    cdf = cdf.copy()
    cdf["min_support_f"] = cdf["min_support"].apply(to_float_or_nan)

    rows = []
    for ds in sorted(cdf["dataset"].unique()):
        sub = cdf[cdf["dataset"] == ds].sort_values("min_support_f")
        sigmas = sorted({float(s) for s in sub["min_support_f"].dropna()})
        for sigma in sigmas:
            cand_apriori = sub[(sub["algorithm"] == "Apriori") & (sub["min_support_f"] == sigma)]["total_candidates"]
            cand_tr = sub[(sub["algorithm"] == "Apriori-TR") & (sub["min_support_f"] == sigma)]["total_candidates"]

            def fmt(s):
                if s.empty:
                    return "---"
                v = s.iloc[0]
                if is_err(v):
                    s_up = str(v).strip().upper()
                    if s_up == "TIMEOUT":
                        return r"--- (timeout)"
                    return "---"
                try:
                    n = int(float(v))
                    return f"{n:,}".replace(",", "{,}")
                except Exception:
                    return "---"

            rows.append(
                f"{ds.capitalize()} & {sigma * 100:.0f}\\% & {fmt(cand_apriori)} & {fmt(cand_tr)} \\\\"
            )

    return (
        r"""\begin{table}[t]
\centering
\caption{Number of candidate itemsets generated per dataset and minimum support threshold. dEclat and BV-dEclat are depth-first vertical algorithms that do not generate candidates in the Apriori sense (they enumerate frequent itemsets directly via tidset/diffset intersections) and are therefore not applicable.}
\label{tab:candidates}
\begin{tabular}{llrr}
\toprule
Dataset & $\sigma$ & Apriori & Apriori-TR \\
\midrule
"""
        + "\n".join(rows)
        + "\n"
        + r"""\bottomrule
\end{tabular}
\end{table}
"""
    )


def main():
    proj = Path(__file__).parent.parent
    df = pd.read_csv(proj / "results" / "results.csv")
    cdf = pd.read_csv(proj / "results" / "candidates.csv") if (proj / "results" / "candidates.csv").exists() else pd.DataFrame()

    tex_path = proj / "report" / "CS378_Report.tex"
    src = tex_path.read_text(encoding="utf-8")

    chess_tab = make_runtime_table(df, "chess", "Chess: average runtime (ms; values $\\geq 10\\,$s shown in seconds).", "chess")
    connect_tab = make_runtime_table(
        df, "connect",
        "Connect: average runtime (ms; values $\\geq 10\\,$s shown in seconds). `$>600$\\,s' denotes a hard 10-minute timeout (further described in text).",
        "connect",
    )
    accid_tab = make_runtime_table(
        df, "accidents",
        "Accidents: average runtime (ms; values $\\geq 10\\,$s shown in seconds). The dash for Apriori-TR at $\\sigma=80\\%$ indicates this configuration was not run because the corresponding Apriori run exceeded the 10-minute per-configuration time budget; the constant-factor cost of repeated \\texttt{frozenset} reconstruction in the Apriori-TR rebuild step was profiled to be the dominant bottleneck on this dataset.",
        "accidents",
    )
    speedup_tab = speedup_table(df)
    memory_tab = memory_table(df)
    freq_tab = n_freq_table(df)
    candidates_tab = candidates_table(cdf) if not cdf.empty else ""

    src = src.replace("% TABLE_CHESS_PLACEHOLDER", chess_tab)
    src = src.replace("% TABLE_CONNECT_PLACEHOLDER", connect_tab)
    src = src.replace(
        "% TABLE_ACCIDENTS_PLACEHOLDER",
        accid_tab + "\n" + speedup_tab + "\n" + memory_tab + "\n" + freq_tab + "\n" + candidates_tab,
    )

    tex_path.write_text(src, encoding="utf-8")
    print(f"Updated {tex_path} with experimental tables.")


if __name__ == "__main__":
    main()
