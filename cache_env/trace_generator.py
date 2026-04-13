"""
trace_generator.py
──────────────────
Synthetic workload trace generation for NeuroCache training.

Four workload patterns (matching your proposal):
  • uniform      — every item equally likely (worst case for LRU/LFU)
  • zipfian      — power-law popularity (realistic web workload)
  • temporal     — popularity shifts mid-trace (tests adaptability)
  • scan_heavy   — periodic sequential scans pollute the cache
"""

from __future__ import annotations

import random
from typing import Literal

import numpy as np

WorkloadType = Literal["uniform", "zipfian", "temporal", "scan_heavy", "mixed", "hard"]


def generate_trace(
    n_items: int,
    trace_len: int,
    workload: WorkloadType = "zipfian",
    zipf_alpha: float = 1.2,
    scan_period: int = 200,
    scan_length: int = 50,
    seed: int | None = None,
) -> list[int]:
    """
    Generate a synthetic access trace.

    Parameters
    ----------
    n_items     : Universe size (number of distinct cacheable items).
    trace_len   : Total number of accesses to generate.
    workload    : One of 'uniform', 'zipfian', 'temporal', 'scan_heavy', 'mixed'.
    zipf_alpha  : Zipfian exponent (higher → more skewed).  Typical: 1.0–1.5.
    scan_period : How often (in ticks) a sequential scan starts.
    scan_length : How many sequential items a scan touches.
    seed        : RNG seed for reproducibility.
    """
    rng = np.random.default_rng(seed)

    if workload == "uniform":
        return _uniform(n_items, trace_len, rng)
    elif workload == "zipfian":
        return _zipfian(n_items, trace_len, zipf_alpha, rng)
    elif workload == "temporal":
        return _temporal(n_items, trace_len, zipf_alpha, rng)
    elif workload == "scan_heavy":
        return _scan_heavy(n_items, trace_len, scan_period, scan_length, rng)
    elif workload == "mixed":
        return _mixed(n_items, trace_len, zipf_alpha, scan_period, scan_length, rng)
    elif workload == "hard":
        return _hard(n_items, trace_len, zipf_alpha, scan_period, scan_length, rng)
    else:
        raise ValueError(f"Unknown workload: {workload!r}")


# ──────────────────────────────────────────────────────────────────────────────
# Individual generators
# ──────────────────────────────────────────────────────────────────────────────

def _uniform(n_items: int, trace_len: int, rng: np.random.Generator) -> list[int]:
    return rng.integers(0, n_items, size=trace_len).tolist()


def _zipfian(
    n_items: int, trace_len: int, alpha: float, rng: np.random.Generator
) -> list[int]:
    """
    Zipf distribution via the rejection-inversion method.
    Items ranked 1..n_items, probability ∝ rank^{-alpha}.
    """
    weights = np.arange(1, n_items + 1, dtype=np.float64) ** (-alpha)
    weights /= weights.sum()
    return rng.choice(n_items, size=trace_len, p=weights).tolist()


def _temporal(
    n_items: int, trace_len: int, alpha: float, rng: np.random.Generator
) -> list[int]:
    """
    Popularity shifts at random points: simulates viral trends or batch jobs.
    The hot set is rotated 3–5 times across the trace.
    """
    trace: list[int] = []
    n_phases = rng.integers(3, 6)
    phase_lengths = _split(trace_len, int(n_phases))

    for phase_len in phase_lengths:
        # Randomly offset the hot items
        offset = int(rng.integers(0, n_items // 2))
        shifted_items = np.arange(n_items)
        shifted_items = (shifted_items + offset) % n_items

        weights = np.arange(1, n_items + 1, dtype=np.float64) ** (-alpha)
        weights /= weights.sum()

        trace.extend(shifted_items[rng.choice(n_items, size=phase_len, p=weights)].tolist())

    return trace[:trace_len]


def _scan_heavy(
    n_items: int,
    trace_len: int,
    scan_period: int,
    scan_length: int,
    rng: np.random.Generator,
) -> list[int]:
    """
    Background Zipf workload punctuated by sequential scans that stride
    through cold items — exactly the pattern LRU struggles with.
    """
    weights = np.arange(1, n_items + 1, dtype=np.float64) ** (-1.0)
    weights /= weights.sum()
    background = rng.choice(n_items, size=trace_len, p=weights).tolist()

    trace = []
    scan_start = rng.integers(max(1, n_items - scan_length * 4), n_items)
    tick = 0
    next_scan = scan_period

    while tick < trace_len:
        if tick >= next_scan:
            # Inject a scan of `scan_length` sequential cold items
            scan_items = [(int(scan_start) + i) % n_items for i in range(scan_length)]
            trace.extend(scan_items[: trace_len - tick])
            tick += scan_length
            next_scan += scan_period
            # Advance scan window for next scan
            scan_start = (scan_start + scan_length) % n_items
        else:
            trace.append(background[tick])
            tick += 1

    return trace[:trace_len]


def _mixed(
    n_items: int,
    trace_len: int,
    alpha: float,
    scan_period: int,
    scan_length: int,
    rng: np.random.Generator,
) -> list[int]:
    """Blend of all four workloads, randomly interleaved."""
    quarter = trace_len // 4
    traces = [
        _uniform(n_items, quarter, rng),
        _zipfian(n_items, quarter, alpha, rng),
        _temporal(n_items, quarter, alpha, rng),
        _scan_heavy(n_items, trace_len - 3 * quarter, scan_period, scan_length, rng),
    ]
    combined = []
    for t in traces:
        combined.extend(t)
    # Shuffle at the chunk level to avoid trivial pattern detection
    rng.shuffle(combined)  # type: ignore[arg-type]
    return combined[:trace_len]


def _hard(
    n_items: int,
    trace_len: int,
    alpha: float,
    scan_period: int,
    scan_length: int,
    rng: np.random.Generator,
) -> list[int]:
    """
    Hard training workload: zipfian + temporal + scan_heavy, NO uniform.

    Uniform is unlearnable noise — every policy scores ~0.21 regardless.
    Including it in training wastes 25% of the gradient signal on a pattern
    the agent can never improve on.  This workload gives equal weight to
    the three patterns where the DQN can actually beat baselines.
    """
    third = trace_len // 3
    traces = [
        _zipfian(n_items, third, alpha, rng),
        _temporal(n_items, third, alpha, rng),
        _scan_heavy(n_items, trace_len - 2 * third, scan_period, scan_length, rng),
    ]
    combined = []
    for t in traces:
        combined.extend(t)
    rng.shuffle(combined)  # type: ignore[arg-type]
    return combined[:trace_len]


# ──────────────────────────────────────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────────────────────────────────────

def _split(total: int, n: int) -> list[int]:
    """Split `total` into `n` roughly equal integer parts."""
    base, rem = divmod(total, n)
    return [base + (1 if i < rem else 0) for i in range(n)]