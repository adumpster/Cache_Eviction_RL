"""
tests/test_simulator.py
───────────────────────
Correctness tests for the cache simulator.

Run:  pytest tests/ -v
"""

import math
import pytest
import numpy as np

from cache_env import (
    CacheSimulator,
    NeuroCacheEnv,
    generate_trace,
    policy_lru,
    policy_lfu,
    policy_random,
    ARCPolicy,
)


# ─────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────

def run_policy(sim: CacheSimulator, policy) -> float:
    while not sim.done:
        hit, evict = sim.access_next()
        if evict:
            sim.evict_and_insert(policy(sim))
    return sim.hit_rate


# ─────────────────────────────────────────────────────────────
# CacheSimulator correctness
# ─────────────────────────────────────────────────────────────

class TestCacheSimulator:

    def test_all_misses_cold_start(self):
        """First access to N distinct items → N misses."""
        sim = CacheSimulator(4)
        sim.load_trace([0, 1, 2, 3])
        run_policy(sim, policy_lru)
        assert sim.misses == 4
        assert sim.hits == 0

    def test_repeated_item_hits(self):
        """Accessing the same item repeatedly after first miss."""
        sim = CacheSimulator(4)
        sim.load_trace([7] * 10)
        run_policy(sim, policy_lru)
        assert sim.misses == 1
        assert sim.hits == 9

    def test_occupancy_never_exceeds_capacity(self):
        """Occupancy must never exceed capacity."""
        sim = CacheSimulator(8)
        trace = generate_trace(50, 500, "zipfian", seed=0)
        sim.load_trace(trace)
        while not sim.done:
            assert sim.occupancy <= sim.capacity
            hit, evict = sim.access_next()
            if evict:
                sim.evict_and_insert(policy_lru(sim))

    def test_item_to_slot_consistency(self):
        """_item_to_slot must always match slots array."""
        sim = CacheSimulator(4)
        trace = list(range(20))
        sim.load_trace(trace)
        while not sim.done:
            hit, evict = sim.access_next()
            if evict:
                sim.evict_and_insert(policy_lru(sim))
            # Check consistency
            for item_id, slot_idx in sim._item_to_slot.items():
                assert sim.slots[slot_idx].item_id == item_id, (
                    f"item {item_id} maps to slot {slot_idx} "
                    f"but slot holds {sim.slots[slot_idx].item_id}"
                )

    def test_hit_rate_sane_range(self):
        """Hit rate must be in [0, 1]."""
        sim = CacheSimulator(16)
        trace = generate_trace(100, 1000, "zipfian", seed=1)
        sim.load_trace(trace)
        run_policy(sim, policy_lru)
        assert 0.0 <= sim.hit_rate <= 1.0

    def test_hits_plus_misses_equals_trace_len(self):
        """hits + misses == len(trace) (every access counted)."""
        n = 500
        sim = CacheSimulator(32)
        trace = generate_trace(100, n, "mixed", seed=2)
        sim.load_trace(trace)
        run_policy(sim, policy_lru)
        assert sim.hits + sim.misses == n

    def test_reset_clears_state(self):
        sim = CacheSimulator(8)
        trace = generate_trace(50, 200, "uniform", seed=3)
        sim.load_trace(trace)
        run_policy(sim, policy_lru)
        first_hr = sim.hit_rate

        sim.reset()
        assert sim.hits == 0
        assert sim.misses == 0
        assert sim.occupancy == 0
        assert sim.tick == 0

    def test_invalid_slot_raises(self):
        sim = CacheSimulator(4)
        sim.load_trace([99, 1, 2, 3, 4])
        # Fill cache
        for _ in range(4):
            hit, evict = sim.access_next()
        # Now access item 4 → should need eviction
        sim.access_next()
        with pytest.raises(ValueError):
            sim.evict_and_insert(-1)
        with pytest.raises(ValueError):
            sim.evict_and_insert(4)

    def test_evict_and_insert_without_pending_raises(self):
        sim = CacheSimulator(4)
        sim.load_trace([0])
        with pytest.raises(RuntimeError):
            sim.evict_and_insert(0)

    def test_lru_evicts_oldest(self):
        """LRU should evict the item accessed least recently."""
        sim = CacheSimulator(3)
        # Access 0, 1, 2 (fills cache), then 3 (eviction needed)
        sim.load_trace([0, 1, 2, 3])
        for _ in range(3):
            sim.access_next()
        hit, evict = sim.access_next()  # access 3
        assert evict
        slot = policy_lru(sim)
        # Item 0 was accessed first → should be in the LRU slot
        assert sim.slots[slot].item_id == 0

    def test_lfu_evicts_least_frequent(self):
        """LFU should evict the least frequently used item."""
        sim = CacheSimulator(3)
        # Fill with 0, 1, 2; then rehit 0 and 1 multiple times
        sim.load_trace([0, 1, 2, 0, 0, 1, 3])
        while not sim.done:
            hit, evict = sim.access_next()
            if evict:
                # Item 2 has freq=1, items 0,1 have freq>1 → LFU should pick 2
                slot = policy_lfu(sim)
                assert sim.slots[slot].item_id == 2
                sim.evict_and_insert(slot)
                break  # one eviction test is enough


# ─────────────────────────────────────────────────────────────
# Trace generator
# ─────────────────────────────────────────────────────────────

class TestTraceGenerator:

    @pytest.mark.parametrize("workload", ["uniform", "zipfian", "temporal",
                                           "scan_heavy", "mixed"])
    def test_length(self, workload):
        trace = generate_trace(100, 1000, workload, seed=0)
        assert len(trace) == 1000

    @pytest.mark.parametrize("workload", ["uniform", "zipfian", "temporal",
                                           "scan_heavy", "mixed"])
    def test_items_in_universe(self, workload):
        n_items = 50
        trace = generate_trace(n_items, 500, workload, seed=0)
        assert all(0 <= x < n_items for x in trace)

    def test_zipfian_skew(self):
        """In Zipfian, item 0 should be accessed far more than item 99."""
        trace = generate_trace(100, 10_000, "zipfian", zipf_alpha=1.5, seed=5)
        counts = {}
        for x in trace:
            counts[x] = counts.get(x, 0) + 1
        top = counts.get(0, 0)
        bottom = counts.get(99, 0)
        assert top > bottom * 2, "Expected Zipfian skew"

    def test_reproducible_with_seed(self):
        t1 = generate_trace(100, 500, "zipfian", seed=42)
        t2 = generate_trace(100, 500, "zipfian", seed=42)
        assert t1 == t2


# ─────────────────────────────────────────────────────────────
# Gymnasium environment
# ─────────────────────────────────────────────────────────────

class TestNeuroCacheEnv:

    def test_obs_shape(self):
        env = NeuroCacheEnv(capacity=16)
        obs, _ = env.reset()
        assert obs.shape == (16 * 5 + 3,)

    def test_obs_in_bounds(self):
        env = NeuroCacheEnv(capacity=8, n_items=50, trace_len=500)
        obs, _ = env.reset()
        assert np.all(obs >= 0.0) and np.all(obs <= 1.0)

    def test_step_returns_correct_types(self):
        env = NeuroCacheEnv(capacity=8, n_items=30, trace_len=200)
        obs, _ = env.reset()
        obs2, rew, done, trunc, info = env.step(0)
        assert isinstance(obs2, np.ndarray)
        assert isinstance(rew, float)
        assert isinstance(done, bool)
        assert "hit_rate" in info

    def test_episode_terminates(self):
        env = NeuroCacheEnv(capacity=8, n_items=30, trace_len=200)
        obs, _ = env.reset()
        done = False
        steps = 0
        while not done:
            action = env.action_space.sample()
            obs, rew, done, _, _ = env.step(action)
            steps += 1
            assert steps < 10_000, "Episode should terminate"

    def test_reward_is_negative_on_step(self):
        """Every step is triggered by a miss → reward must be -1."""
        env = NeuroCacheEnv(capacity=4, n_items=30, trace_len=200)
        env.reset()
        _, rew, _, _, _ = env.step(0)
        assert rew == -1.0

    def test_obs_all_zeros_before_reset(self):
        """get_state_array on empty cache returns zeros."""
        sim = CacheSimulator(8)
        arr = sim.get_state_array(-1)
        assert np.all(arr == 0.0)

    def test_fresh_trace_each_episode(self):
        """Two resets with different seeds should produce different traces."""
        env = NeuroCacheEnv(capacity=8, n_items=100, trace_len=500, seed=10)
        env.reset()
        t1 = list(env.sim._trace)
        env.reset()
        t2 = list(env.sim._trace)
        assert t1 != t2, "Each episode should use a fresh trace"

    def test_action_space_valid(self):
        env = NeuroCacheEnv(capacity=16)
        assert env.action_space.n == 16

    def test_random_policy_runs_full_episode(self):
        env = NeuroCacheEnv(capacity=8, n_items=50, trace_len=500)
        obs, _ = env.reset()
        done = False
        while not done:
            _, _, done, _, info = env.step(env.action_space.sample())
        assert info["hits"] + info["misses"] == 500
