"""
benchmark.py
────────────
Compare DQN agent against all baseline policies across workload types.

Usage
─────
  python benchmark.py                                 # use best saved model
  python benchmark.py --model models/neurocache_dqn_final.zip
  python benchmark.py --episodes 50 --capacity 64
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np

from cache_env import (
    CacheSimulator,
    NeuroCacheEnv,
    ARCPolicy,
    generate_trace,
    policy_lru,
    policy_lfu,
    policy_random,
)

WORKLOADS = ["uniform", "zipfian", "temporal", "scan_heavy"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model",     type=str,  default="models/best_model.zip")
    p.add_argument("--capacity",  type=int,  default=64)
    p.add_argument("--n_items",   type=int,  default=500)
    p.add_argument("--trace_len", type=int,  default=5_000)
    p.add_argument("--episodes",  type=int,  default=30)
    p.add_argument("--seed",      type=int,  default=77)
    return p.parse_args()


def run_simulator_policy(sim: CacheSimulator, policy) -> float:
    """Run a baseline policy on a pre-loaded simulator. Returns hit rate."""
    while not sim.done:
        hit, needs_eviction = sim.access_next()
        if needs_eviction:
            sim.evict_and_insert(policy(sim))
    return sim.hit_rate


def run_arc(sim: CacheSimulator, arc: ARCPolicy) -> float:
    arc.reset()
    while not sim.done:
        hit, needs_eviction = sim.access_next()
        if hit:
            arc.notify_hit(
                sim.slots[sim._item_to_slot[sim._trace[sim._trace_pos - 1]]].item_id
                if sim._trace_pos > 0 else -1,
                -1,
            )
        if needs_eviction:
            slot = arc(sim)
            sim.evict_and_insert(slot)
    return sim.hit_rate


def run_dqn(model, args: argparse.Namespace, trace: list[int]) -> float:
    """
    Run the DQN model on an already-generated trace.

    We drive the CacheSimulator directly — same loop as the baseline
    policies — calling model.predict() only at eviction decision points.
    This guarantees the DQN sees the exact same trace as every baseline.
    """
    from cache_env.cache_simulator import CacheSimulator

    sim = CacheSimulator(args.capacity)
    sim.load_trace(trace)

    while not sim.done:
        hit, needs_eviction = sim.access_next()

        if not needs_eviction:
            continue

        # Build observation and ask the model which slot to evict
        obs = sim.get_state_array(sim.pending_item)
        action, _ = model.predict(obs, deterministic=True)
        slot = int(action)

        # Safety: redirect to LRU if agent picks an empty slot
        if sim.slots[slot].item_id == -1:
            best_slot, best_tick = 0, float("inf")
            for i, s in enumerate(sim.slots):
                if s.item_id != -1 and s.last_access_tick < best_tick:
                    best_tick = s.last_access_tick
                    best_slot = i
            slot = best_slot

        sim.evict_and_insert(slot)

    return sim.hit_rate


def main() -> None:
    args = parse_args()

    # Try to load DQN model
    dqn_model = None
    try:
        from stable_baselines3 import DQN
        if Path(args.model).exists():
            dqn_model = DQN.load(args.model)
            print(f"  Loaded DQN model from {args.model}")
        else:
            print(f"  [WARN] model not found at {args.model} — skipping DQN column")
    except ImportError:
        print("  [WARN] stable_baselines3 not installed — skipping DQN column")

    arc = ARCPolicy(args.capacity)

    # Results table: workload → policy → list[hit_rate]
    results: Dict[str, Dict[str, List[float]]] = {
        w: {"LRU": [], "LFU": [], "Random": [], "ARC": []}
        for w in WORKLOADS
    }
    if dqn_model:
        for w in WORKLOADS:
            results[w]["DQN"] = []

    print(f"\n  Benchmarking {args.episodes} episodes × {len(WORKLOADS)} workloads…\n")

    for ep in range(args.episodes):
        ep_seed = args.seed + ep

        for workload in WORKLOADS:
            trace = generate_trace(
                n_items    = args.n_items,
                trace_len  = args.trace_len,
                workload   = workload,
                seed       = ep_seed,
            )

            # LRU
            sim = CacheSimulator(args.capacity)
            sim.load_trace(trace)
            results[workload]["LRU"].append(run_simulator_policy(sim, policy_lru))

            # LFU
            sim = CacheSimulator(args.capacity)
            sim.load_trace(trace)
            results[workload]["LFU"].append(run_simulator_policy(sim, policy_lfu))

            # Random
            sim = CacheSimulator(args.capacity)
            sim.load_trace(trace)
            results[workload]["Random"].append(run_simulator_policy(sim, policy_random))

            # ARC
            sim = CacheSimulator(args.capacity)
            sim.load_trace(trace)
            results[workload]["ARC"].append(run_arc(sim, arc))

            # DQN
            if dqn_model:
                results[workload]["DQN"].append(
                    run_dqn(dqn_model, args, trace)
                )

    # Print results table
    policies = list(next(iter(results.values())).keys())
    col_w = 10

    header = f"  {'Workload':<14}" + "".join(f"{p:>{col_w}}" for p in policies)
    print(header)
    print("  " + "-" * (14 + col_w * len(policies)))

    for workload in WORKLOADS:
        row = f"  {workload:<14}"
        for p in policies:
            avg = np.mean(results[workload][p])
            row += f"{avg:>{col_w}.4f}"
        print(row)

    print("\n  (values are mean hit rate over", args.episodes, "episodes)")


if __name__ == "__main__":
    main()