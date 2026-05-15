"""Timing and memory metrics for benchmarking FIM algorithms."""
from __future__ import annotations
import time
import tracemalloc
import statistics
from typing import Callable, Any, Tuple


def measure(fn: Callable[..., Any], *args, **kwargs) -> Tuple[Any, float, float]:
    """Run fn once, return (result, elapsed_ms, peak_mem_mb)."""
    tracemalloc.start()
    t0 = time.perf_counter()
    result = fn(*args, **kwargs)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    peak_mb = peak / (1024.0 * 1024.0)
    return result, elapsed_ms, peak_mb


def measure_avg(fn: Callable[..., Any], runs: int, *args, **kwargs) -> dict:
    """Run fn `runs` times. Return averaged timing + peak memory + result from last run."""
    times = []
    mems = []
    result = None
    for _ in range(runs):
        result, t, m = measure(fn, *args, **kwargs)
        times.append(t)
        mems.append(m)
    return {
        "avg_time_ms": statistics.mean(times),
        "median_time_ms": statistics.median(times),
        "min_time_ms": min(times),
        "peak_mem_mb": max(mems),
        "result": result,
    }
