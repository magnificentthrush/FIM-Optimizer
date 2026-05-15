# High-Performance FIM Engine: SIMD-Vectorized BV-dEclat

![Python](https://img.shields.io/badge/python-3.10%2B-blue.svg)
![NumPy](https://img.shields.io/badge/numpy-latest-blue.svg)

This repository contains an optimized Frequent Itemset Mining (FIM) engine. By shifting from classical breadth-first horizontal mining to a depth-first vertical architecture using contiguous bit-vectors, this implementation accelerates pattern discovery by up to 558x on dense transactional workloads while significantly cutting memory consumption.

## Performance Breakthroughs

The optimized BV-dEclat engine was rigorously benchmarked against the classical Apriori algorithm across standard FIMI datasets. 

| Dataset | Transactions | Baseline Apriori Time | Optimized BV-dEclat Time | Avg. Speedup | Peak Memory |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Accidents** (80% supp) | 340,183 | 3,078.70 s | **1.86 s** | **558x** | 157.1 MB |
| **Chess** (75% supp) | 3,196 | 183.70 s | **0.52 s** | **201x** | 10.4 MB |
| **Connect** (95% supp) | 67,557 | 287.10 s | **0.70 s** | **173x** | 11.4 MB |

### Key Optimizations
- **SIMD-Vectorized Diffsets (BV-dEclat):** Replaced standard Python set-based difference sets with contiguous NumPy Boolean arrays. This reduces set intersection execution time to memory-bandwidth bounds using CPU AVX2 instructions.
- **Memory Footprint Slashed:** Reduced peak memory consumption by up to 10x (e.g., from 116.5 MB down to 11.4 MB on the Connect dataset) compared to standard Python-set dEclat implementations.
- **Candidate Elimination:** Bypassed the generation of millions of wasted candidates by exploiting anti-monotonicity in a depth-first search (DFS) pattern.

*(Note: The repository also includes the baseline Apriori, standard dEclat, and a theoretical Apriori-TR optimization for benchmarking and profiling comparisons).*

---

## Quick Start (Windows / PowerShell)

### Requirements
- Python 3.10+
- Packages: `numpy`, `pandas`, `matplotlib`
- Optional (for reference validation): `mlxtend`

```powershell
# Install dependencies
python -m pip install numpy pandas matplotlib mlxtend

# Run the optimized engine on a dataset (prints timing/memory table)
python algorithms\fim.py --dataset chess --min-support 0.70 --runs 3

# Validate 100% accuracy of the optimized implementations against mlxtend
python experiments\verify_correctness.py

# Cross-check all four algorithmic approaches against each other
python experiments\verify_all.py

# Run the full benchmark suite (writes CSVs under results\)
# Note: Baseline Apriori will bottleneck on dense data; use --quick
python experiments\run_benchmarks.py --quick

# Generate performance and scalability plots from results\results.csv
python experiments\make_plots.py