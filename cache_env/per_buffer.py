"""
per_buffer.py
─────────────
Prioritized Experience Replay (PER) buffer for NeuroCache DQN.

Reference: Schaul et al. (2015) "Prioritized Experience Replay" — arXiv:1511.05952

Key idea
────────
Uniform replay wastes time re-learning from transitions the agent already
handles well.  PER samples transitions proportionally to their TD error:

    P(i) = p_i^α / Σ p_j^α

where p_i is the priority (|TD error| + ε), and α controls how much
prioritisation is used (α=0 → uniform, α=1 → full prioritisation).

To correct the non-uniform sampling bias, importance-sampling weights are
applied to each gradient update:

    w_i = (1 / N · 1/P(i))^β

β is annealed from β_start → 1.0 over training to fully correct the bias
by the end (when the policy has stabilised and bias matters most).

Data structure
──────────────
A sum-tree stores priorities in O(1) space with O(log n) update and
O(log n) stratified sampling — critical for a buffer of 100K+ transitions.

The tree has (2 * capacity - 1) nodes:
  • Leaf nodes (indices capacity-1 … 2*capacity-2): store individual priorities
  • Internal nodes: store sum of their children's priorities
  • Root (index 0): stores total priority sum

Integration with SB3 — n_envs caveat
─────────────────────────────────────
SB3's ReplayBuffer stores transitions in shape (buffer_size, n_envs, ...).
When n_envs > 1, each call to add() writes n_envs rows and advances pos
by 1 (storing all envs' transitions in the same slot).

Our SumTree tracks a separate write pointer.  To keep them in sync we
force n_envs=1 at buffer construction time (the VecEnv wrapper handles
the parallelism; the replay buffer itself only needs to store individual
transitions).  This is the standard safe approach used by PER libraries
like stable-baselines3-contrib.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.vec_env import VecNormalize
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Sum-tree
# ──────────────────────────────────────────────────────────────────────────────

class SumTree:
    """
    Binary sum-tree for O(log n) priority sampling.

    Leaves hold individual transition priorities.
    Internal nodes hold the sum of their subtree.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self._write = 0
        self._n_entries = 0

    @property
    def total(self) -> float:
        return float(self._tree[0])

    def _propagate(self, leaf_idx: int, delta: float) -> None:
        idx = leaf_idx
        while idx > 0:
            parent = (idx - 1) // 2
            self._tree[parent] += delta
            idx = parent

    def update(self, leaf_idx: int, priority: float) -> None:
        delta = priority - self._tree[leaf_idx]
        self._tree[leaf_idx] = priority
        self._propagate(leaf_idx, delta)

    def add(self, priority: float) -> int:
        leaf_idx = self._write + self.capacity - 1
        self.update(leaf_idx, priority)
        self._write = (self._write + 1) % self.capacity
        self._n_entries = min(self._n_entries + 1, self.capacity)
        return leaf_idx

    def get(self, value: float):
        idx = 0
        while idx < self.capacity - 1:
            left  = 2 * idx + 1
            right = left + 1
            if value <= self._tree[left]:
                idx = left
            else:
                value -= self._tree[left]
                idx = right
        data_idx = idx - (self.capacity - 1)
        return idx, data_idx, float(self._tree[idx])

    def __len__(self) -> int:
        return self._n_entries


# ──────────────────────────────────────────────────────────────────────────────
# PER replay buffer (SB3-compatible, single-env safe)
# ──────────────────────────────────────────────────────────────────────────────

class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay buffer compatible with SB3's DQN.

    IMPORTANT: always pass n_envs=1 in replay_buffer_kwargs (or let the
    DQN constructor handle it — we override n_envs to 1 internally).
    Use SubprocVecEnv for parallelism at the training level; the replay
    buffer itself should be single-env to keep SumTree indices aligned.

    Parameters (via replay_buffer_kwargs in DQN constructor)
    ──────────────────────────────────────────────────────────
    alpha       : Priority exponent.  0=uniform, 1=full PER.  Default 0.6.
    beta_start  : Initial IS-weight exponent, annealed → 1.0.  Default 0.4.
    beta_steps  : Gradient steps over which to anneal beta.
    eps         : Floor added to |TD error| to prevent zero priority.
    max_priority: Initial priority for new transitions.
    """

    def __init__(
        self,
        buffer_size: int,
        observation_space,
        action_space,
        device: Union[torch.device, str] = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_steps: int = 500_000,
        eps: float = 1e-6,
        max_priority: float = 1.0,
        **kwargs,
    ) -> None:
        # Force n_envs=1 — this is the key fix.
        # SB3's buffer with n_envs>1 uses a (buffer_size, n_envs, ...) layout.
        # Our SumTree uses flat indices 0..buffer_size-1.
        # With n_envs=1 the layouts are identical and indices are safe.
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device=device,
            n_envs=1,                        # ← always 1, regardless of VecEnv
            optimize_memory_usage=optimize_memory_usage,
            **kwargs,
        )
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.eps = eps
        self.max_priority = max_priority

        self._tree = SumTree(self.buffer_size)
        self._beta_step = 0
        self._last_leaf_indices: Optional[np.ndarray] = None
        self._last_weights: Optional[np.ndarray] = None

    @property
    def beta(self) -> float:
        frac = min(self._beta_step / max(self.beta_steps, 1), 1.0)
        return self.beta_start + frac * (1.0 - self.beta_start)

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        # When called from a VecEnv with n_envs>1, SB3 passes arrays of
        # shape (n_envs, ...).  We flatten each env's transition separately
        # so the buffer stays single-env and our SumTree stays in sync.
        if isinstance(reward, np.ndarray) and reward.ndim > 0:
            n = reward.shape[0]
            for i in range(n):
                super().add(
                    obs[i]      if obs.ndim > 1 else obs,
                    next_obs[i] if next_obs.ndim > 1 else next_obs,
                    action[i]   if action.ndim > 0 else action,
                    np.array([reward[i]]),
                    np.array([done[i]]),
                    [infos[i]] if isinstance(infos, (list, tuple)) else infos,
                )
                self._tree.add(self.max_priority ** self.alpha)
        else:
            super().add(obs, next_obs, action, reward, done, infos)
            self._tree.add(self.max_priority ** self.alpha)

    def sample(
        self,
        batch_size: int,
        env: Optional[VecNormalize] = None,
    ) -> ReplayBufferSamples:
        n = len(self._tree)
        if n == 0:
            raise RuntimeError("Cannot sample from empty PER buffer")

        # Clamp batch_size to available entries
        batch_size = min(batch_size, n)

        # Stratified sampling over [0, total_priority]
        segment = self._tree.total / batch_size
        leaf_indices = np.zeros(batch_size, dtype=np.int64)
        data_indices = np.zeros(batch_size, dtype=np.int64)
        priorities   = np.zeros(batch_size, dtype=np.float64)

        for i in range(batch_size):
            v = np.random.uniform(segment * i, segment * (i + 1))
            leaf_idx, data_idx, priority = self._tree.get(v)
            # Guard: data_idx must be within valid written range
            data_idx = int(data_idx) % max(self.buffer_size, 1)
            leaf_indices[i] = leaf_idx
            data_indices[i] = data_idx
            priorities[i]   = max(priority, self.eps)

        self._last_leaf_indices = leaf_indices
        self._beta_step += 1

        # Importance-sampling weights
        probs   = priorities / (self._tree.total + 1e-12)
        weights = (n * probs) ** (-self.beta)
        weights /= weights.max()
        self._last_weights = weights.astype(np.float32)

        return self._get_samples(data_indices, env=env)

    def update_priorities(self, td_errors: np.ndarray) -> None:
        """Update priorities after a gradient step with per-sample TD errors."""
        if self._last_leaf_indices is None:
            return
        priorities = (np.abs(td_errors) + self.eps) ** self.alpha
        self.max_priority = max(self.max_priority, float(priorities.max()))
        for leaf_idx, p in zip(self._last_leaf_indices, priorities):
            self._tree.update(int(leaf_idx), float(p))


Reference: Schaul et al. (2015) "Prioritized Experience Replay" — arXiv:1511.05952

Key idea
────────
Uniform replay wastes time re-learning from transitions the agent already
handles well.  PER samples transitions proportionally to their TD error:

    P(i) = p_i^α / Σ p_j^α

where p_i is the priority (|TD error| + ε), and α controls how much
prioritisation is used (α=0 → uniform, α=1 → full prioritisation).

To correct the non-uniform sampling bias, importance-sampling weights are
applied to each gradient update:

    w_i = (1 / N · 1/P(i))^β

β is annealed from β_start → 1.0 over training to fully correct the bias
by the end (when the policy has stabilised and bias matters most).

Data structure
──────────────
A sum-tree stores priorities in O(1) space with O(log n) update and
O(log n) stratified sampling — critical for a buffer of 100K+ transitions.

The tree has (2 * capacity - 1) nodes:
  • Leaf nodes (indices capacity-1 … 2*capacity-2): store individual priorities
  • Internal nodes: store sum of their children's priorities
  • Root (index 0): stores total priority sum

Sampling a transition:
  1. Draw a uniform value v in [0, total_priority]
  2. Traverse the tree from root: go left if v ≤ left_child, else
     subtract left and go right
  3. The leaf reached is the sampled transition

Integration with SB3
────────────────────
SB3's DQN uses its own ReplayBuffer internally.  To inject PER, we
subclass SB3's ReplayBuffer and override `sample()`, then pass the
class via `replay_buffer_class` and parameters via `replay_buffer_kwargs`.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import numpy as np
from stable_baselines3.common.buffers import ReplayBuffer
from stable_baselines3.common.type_aliases import ReplayBufferSamples
from stable_baselines3.common.vec_env import VecNormalize
import torch


# ──────────────────────────────────────────────────────────────────────────────
# Sum-tree
# ──────────────────────────────────────────────────────────────────────────────

class SumTree:
    """
    Binary sum-tree for O(log n) priority sampling.

    Leaves hold individual transition priorities.
    Internal nodes hold the sum of their subtree.

    Parameters
    ----------
    capacity : int
        Number of leaf nodes (must be a positive integer).
        The tree allocates (2 * capacity - 1) nodes total.
    """

    def __init__(self, capacity: int) -> None:
        self.capacity = capacity
        self._tree = np.zeros(2 * capacity - 1, dtype=np.float64)
        self._write = 0          # next leaf to overwrite (circular)
        self._n_entries = 0      # how many leaves are populated

    @property
    def total(self) -> float:
        return float(self._tree[0])

    def _propagate(self, leaf_idx: int, delta: float) -> None:
        """Propagate a priority change from a leaf up to the root."""
        idx = leaf_idx
        while idx > 0:
            parent = (idx - 1) // 2
            self._tree[parent] += delta
            idx = parent

    def update(self, leaf_idx: int, priority: float) -> None:
        """Set the priority of leaf `leaf_idx` (tree index, not data index)."""
        delta = priority - self._tree[leaf_idx]
        self._tree[leaf_idx] = priority
        self._propagate(leaf_idx, delta)

    def add(self, priority: float) -> int:
        """
        Add a new entry with the given priority.
        Returns the tree-index of the leaf that was written.
        """
        leaf_idx = self._write + self.capacity - 1
        self.update(leaf_idx, priority)

        self._write = (self._write + 1) % self.capacity
        self._n_entries = min(self._n_entries + 1, self.capacity)
        return leaf_idx

    def get(self, value: float):
        """
        Retrieve the leaf whose prefix-sum range contains `value`.

        Returns
        -------
        leaf_idx  : tree index of the sampled leaf
        data_idx  : buffer index (leaf_idx - capacity + 1)
        priority  : priority stored at that leaf
        """
        idx = 0   # start at root
        while idx < self.capacity - 1:
            left = 2 * idx + 1
            right = left + 1
            if value <= self._tree[left]:
                idx = left
            else:
                value -= self._tree[left]
                idx = right

        data_idx = idx - (self.capacity - 1)
        return idx, data_idx, float(self._tree[idx])

    def __len__(self) -> int:
        return self._n_entries


# ──────────────────────────────────────────────────────────────────────────────
# PER replay buffer (SB3-compatible)
# ──────────────────────────────────────────────────────────────────────────────

class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay buffer, compatible with SB3's DQN.

    Parameters (passed via replay_buffer_kwargs in DQN constructor)
    ──────────────────────────────────────────────────────────────
    alpha       : Priority exponent.  0 = uniform, 1 = full PER.
                  Typical: 0.6
    beta_start  : Initial IS-weight exponent.  Annealed → 1.0 by end of training.
                  Typical: 0.4
    beta_steps  : Number of gradient steps over which to anneal beta.
                  Set to total_timesteps / train_freq.
    eps         : Small constant added to |TD error| to ensure non-zero priority.
    max_priority: Initial priority for new transitions (before first TD error update).
    """

    def __init__(
        self,
        buffer_size: int,
        observation_space,
        action_space,
        device: Union[torch.device, str] = "auto",
        n_envs: int = 1,
        optimize_memory_usage: bool = False,
        # PER-specific
        alpha: float = 0.6,
        beta_start: float = 0.4,
        beta_steps: int = 500_000,
        eps: float = 1e-6,
        max_priority: float = 1.0,
        **kwargs,
    ) -> None:
        super().__init__(
            buffer_size,
            observation_space,
            action_space,
            device=device,
            n_envs=n_envs,
            optimize_memory_usage=optimize_memory_usage,
            **kwargs,
        )
        self.alpha = alpha
        self.beta_start = beta_start
        self.beta_steps = beta_steps
        self.eps = eps
        self.max_priority = max_priority

        self._tree = SumTree(self.buffer_size)
        self._beta_schedule_step = 0

        # Leaf indices of the last sampled batch (for priority updates)
        self._last_leaf_indices: Optional[np.ndarray] = None

    @property
    def beta(self) -> float:
        """Linearly anneal beta from beta_start → 1.0."""
        frac = min(self._beta_schedule_step / max(self.beta_steps, 1), 1.0)
        return self.beta_start + frac * (1.0 - self.beta_start)

    def add(self, obs, next_obs, action, reward, done, infos) -> None:
        """Add a transition with max priority so it gets replayed at least once."""
        # Write to the underlying array via parent
        super().add(obs, next_obs, action, reward, done, infos)
        # Give new transitions the current max priority (ensures they're seen)
        p = self.max_priority ** self.alpha
        self._tree.add(p)

    def sample(
        self,
        batch_size: int,
        env: Optional[VecNormalize] = None,
    ) -> ReplayBufferSamples:
        """
        Stratified sampling: divide [0, total_priority] into batch_size
        equal segments and sample one value per segment.

        This gives better coverage than purely random sampling.
        """
        n = len(self._tree)
        if n == 0:
            raise RuntimeError("Cannot sample from empty PER buffer")

        segment = self._tree.total / batch_size
        leaf_indices = np.zeros(batch_size, dtype=np.int64)
        data_indices = np.zeros(batch_size, dtype=np.int64)
        priorities   = np.zeros(batch_size, dtype=np.float64)

        for i in range(batch_size):
            lo = segment * i
            hi = segment * (i + 1)
            value = np.random.uniform(lo, hi)
            leaf_idx, data_idx, priority = self._tree.get(value)
            leaf_indices[i] = leaf_idx
            data_indices[i] = data_idx % n   # guard against stale indices
            priorities[i]   = max(priority, self.eps)

        self._last_leaf_indices = leaf_indices
        self._beta_schedule_step += 1

        # Importance-sampling weights to correct for non-uniform sampling
        probs = priorities / (self._tree.total + 1e-12)
        weights = (n * probs) ** (-self.beta)
        weights /= weights.max()   # normalise so max weight = 1
        weights = weights.astype(np.float32)

        # Gather the actual transitions from the parent buffer arrays
        data = self._get_samples(data_indices, env=env)

        # Attach IS weights to the info — SB3's DQN doesn't use them natively,
        # but they're available if you subclass the policy's train() method.
        # For now we return the standard ReplayBufferSamples; the weights are
        # stored on self for external access.
        self._last_weights = weights
        return data

    def update_priorities(self, td_errors: np.ndarray) -> None:
        """
        Update priorities after a gradient step.

        Call this immediately after loss.backward() with the per-sample
        TD errors from the batch.

        Parameters
        ----------
        td_errors : shape (batch_size,) — |Q(s,a) - target| for each sample
        """
        if self._last_leaf_indices is None:
            return
        priorities = (np.abs(td_errors) + self.eps) ** self.alpha
        self.max_priority = max(self.max_priority, float(priorities.max()))
        for leaf_idx, p in zip(self._last_leaf_indices, priorities):
            self._tree.update(int(leaf_idx), float(p))