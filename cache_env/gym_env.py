"""
gym_env.py
──────────
Gymnasium-compatible environment for NeuroCache.

Key design decisions
────────────────────
1.  The environment generates a FRESH trace on every reset() call.
    This forces the agent to generalise across workload types instead
    of memorising a single trace.

2.  The agent only sees decision points — moments when the cache is
    full and a miss has occurred.  All hits and misses-with-free-slots
    are auto-resolved inside step().  This keeps episodes dense with
    learning signal.

3.  Reward design — CRITICAL:
      step() returns the NET reward accumulated between two consecutive
      eviction decisions:

        reward = (hits between now and next eviction) - 1

      The -1 is the penalty for the current miss/eviction.
      The +hits is the credit for choosing a slot that keeps useful
      items alive long enough to be re-accessed.

      Why not just return -1 always?
      ────────────────────────────────
      If step() always returns -1 regardless of the action taken,
      all Q-values converge to the same value — the agent can't
      distinguish good evictions from bad ones, and the loss goes
      to near-zero while the policy stays random.  The reward MUST
      vary based on what happens after the action.

4.  `info` dict always contains `{"hit_rate": float, "hits": int,
    "misses": int}` for TensorBoard logging.

Episode termination
───────────────────
An episode ends when the trace is exhausted.  The episode length
equals the number of eviction decisions made (not total accesses),
so it varies per trace.  SB3 handles variable-length episodes fine.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import numpy as np
import gymnasium as gym
from gymnasium import spaces

from .cache_simulator import CacheSimulator
from .trace_generator import WorkloadType, generate_trace


# ──────────────────────────────────────────────────────────────────────────────
# Environment
# ──────────────────────────────────────────────────────────────────────────────

class NeuroCacheEnv(gym.Env):
    """
    NeuroCache Gymnasium environment.

    Observation space
    -----------------
    Flat Box(capacity × 5 + 3,) with all values in [0, 1].
    See CacheSimulator.get_state_array() for the layout.

    Action space
    ------------
    Discrete(capacity) — the index of the slot to evict.
    Invalid actions (empty slots) are mapped to a random occupied slot
    at inference time so training never crashes.

    Parameters
    ----------
    capacity      : Cache size (number of slots).
    n_items       : Universe of distinct cacheable items.
    trace_len     : Accesses per episode.
    workload      : 'uniform' | 'zipfian' | 'temporal' | 'scan_heavy' | 'mixed'.
                    Pass 'mixed' to train on all patterns simultaneously.
    zipf_alpha    : Zipfian skew exponent.
    seed          : Base RNG seed (incremented each episode for variety).
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        capacity: int = 32,
        n_items: int = 150,
        trace_len: int = 2_000,
        workload: WorkloadType = "zipfian",
        zipf_alpha: float = 1.2,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__()

        self.capacity   = capacity
        self.n_items    = n_items
        self.trace_len  = trace_len
        self.workload   = workload
        self.zipf_alpha = zipf_alpha
        self._base_seed = seed
        self._episode_count = 0

        # Spaces — 6 features per slot + 3 global features
        obs_dim = capacity * 6 + 3
        self.observation_space = spaces.Box(
            low=0.0, high=1.0, shape=(obs_dim,), dtype=np.float32
        )
        self.action_space = spaces.Discrete(capacity)

        # Simulator (no trace yet — loaded on reset)
        self.sim = CacheSimulator(capacity)

        # Track which item triggered the current eviction decision
        self._current_request: int = -1

        # Cumulative reward for current episode
        self._episode_reward: float = 0.0

    # ── Gymnasium API ─────────────────────────────────────────────────────────

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)

        self._episode_count += 1
        self._episode_reward = 0.0

        # Use a different seed each episode for trace variety
        ep_seed = (
            (self._base_seed + self._episode_count)
            if self._base_seed is not None
            else None
        )

        trace = generate_trace(
            n_items   = self.n_items,
            trace_len = self.trace_len,
            workload  = self.workload,
            zipf_alpha= self.zipf_alpha,
            seed      = ep_seed,
        )
        self.sim.load_trace(trace)

        # Fast-forward until the first eviction decision point
        # (discard hit count — no reward on reset)
        obs, _ = self._fast_forward()
        info = self._make_info()
        return obs, info

    def step(
        self, action: int
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """
        Execute the agent's chosen eviction action.

        Parameters
        ----------
        action : slot index to evict (0 … capacity-1).

        Returns
        -------
        observation, reward, terminated, truncated, info
        """
        assert self.sim.pending_item != -1, (
            "step() called without a pending eviction — call reset() first"
        )

        # Sanitise action: if agent picks an empty slot, redirect to LRU
        slot = int(action)
        if self.sim.slots[slot].item_id == -1:
            slot = self._fallback_lru()

        self.sim.evict_and_insert(slot)

        # Fast-forward through hits / free-slot misses until next decision.
        # _fast_forward returns (obs, hits_accumulated).
        # reward = hits_accumulated - 1
        #   • -1   : penalty for the miss that just triggered this eviction
        #   • +hits : credit for choosing a slot whose eviction led to more
        #             cache hits before the next eviction was needed.
        # This is the only signal that lets the agent distinguish
        # good evictions from bad ones.
        obs, hits_accumulated = self._fast_forward()
        reward = float(hits_accumulated) - 1.0
        self._episode_reward += reward

        terminated = self.sim.done
        info = self._make_info()

        return obs, reward, terminated, False, info

    def render(self) -> None:
        """Print a brief cache summary (for debugging)."""
        occ = [s for s in self.sim.slots if s.item_id != -1]
        print(
            f"[NeuroCacheEnv] tick={self.sim.tick:6d}  "
            f"hit_rate={self.sim.hit_rate:.3f}  "
            f"occupancy={self.sim.occupancy}/{self.capacity}  "
            f"ep_reward={self._episode_reward:.1f}"
        )

    # ── internal helpers ──────────────────────────────────────────────────────

    def _fast_forward(self) -> tuple[np.ndarray, int]:
        """
        Advance the trace until an eviction decision is needed or the
        episode ends.

        Returns
        -------
        obs             : observation array at the next decision point
                          (or zeros if episode ended).
        hits_accumulated: number of cache hits encountered while
                          fast-forwarding.  This is the positive
                          component of the reward signal.
        """
        hits_accumulated = 0

        while not self.sim.done:
            hit, needs_eviction = self.sim.access_next()

            if hit:
                hits_accumulated += 1
                continue

            if needs_eviction:
                self._current_request = self.sim.pending_item
                return self.sim.get_state_array(self._current_request), hits_accumulated

            # Free-slot miss: inserted automatically, no reward signal

        # Episode done
        self._current_request = -1
        return np.zeros(self.observation_space.shape, dtype=np.float32), hits_accumulated

    def _fallback_lru(self) -> int:
        """Return the LRU slot index (safety net for invalid actions)."""
        best_slot, best_tick = 0, float("inf")
        for i, s in enumerate(self.sim.slots):
            if s.item_id != -1 and s.last_access_tick < best_tick:
                best_tick = s.last_access_tick
                best_slot = i
        return best_slot

    def _make_info(self) -> Dict[str, Any]:
        return {
            "hit_rate"      : self.sim.hit_rate,
            "hits"          : self.sim.hits,
            "misses"        : self.sim.misses,
            "tick"          : self.sim.tick,
            "episode_reward": self._episode_reward,
        }


# ──────────────────────────────────────────────────────────────────────────────
# Registration helper
# ──────────────────────────────────────────────────────────────────────────────

def make_env(rank: int = 0, **kwargs) -> NeuroCacheEnv:
    """
    Factory used by SB3's SubprocVecEnv / make_vec_env.

    Example
    -------
    from stable_baselines3.common.env_util import make_vec_env
    vec_env = make_vec_env(make_env, n_envs=4)
    """
    def _init():
        env = NeuroCacheEnv(**kwargs)
        env.reset(seed=rank)
        return env
    return _init()