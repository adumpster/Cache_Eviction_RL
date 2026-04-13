"""
cache_simulator.py
──────────────────
Pure-Python cache simulator for NeuroCache.

Design contract
───────────────
• Fixed-capacity cache indexed by integer slot (0 … capacity-1).
• Each slot stores one item.  Empty slots are represented by item_id == -1.
• The simulator deliberately contains NO eviction logic.
  The caller (agent or baseline) decides which slot to evict.
• `access(item_id)` fast-forwards through the trace until an eviction
  decision is needed (cache full + miss), then returns control.
• All internal structures use pure Python / NumPy — no C extensions.

Baseline policies (LRU, LFU, ARC, OPT) are self-contained callables
that accept a CacheSimulator snapshot and return a slot index.
"""

from __future__ import annotations

import math
import random
from collections import OrderedDict, defaultdict
from typing import List, Optional, Tuple

import numpy as np


# ──────────────────────────────────────────────────────────────────────────────
# Slot metadata
# ──────────────────────────────────────────────────────────────────────────────

class SlotInfo:
    """Metadata for a single cache slot."""

    __slots__ = ("item_id", "frequency", "last_access_tick", "insert_tick")

    def __init__(self) -> None:
        self.item_id: int = -1          # -1 → empty
        self.frequency: int = 0
        self.last_access_tick: int = 0
        self.insert_tick: int = 0

    def clear(self) -> None:
        self.item_id = -1
        self.frequency = 0
        self.last_access_tick = 0
        self.insert_tick = 0

    def __repr__(self) -> str:
        return (f"Slot(id={self.item_id}, freq={self.frequency}, "
                f"last={self.last_access_tick})")


# ──────────────────────────────────────────────────────────────────────────────
# Core simulator
# ──────────────────────────────────────────────────────────────────────────────

class CacheSimulator:
    """
    Deterministic cache simulator.

    Parameters
    ----------
    capacity : int
        Maximum number of items in the cache (≥ 2).

    Usage
    -----
    sim = CacheSimulator(capacity=64)
    sim.load_trace([3, 1, 4, 1, 5, 9, 2, 6, …])

    while not sim.done:
        hit, needs_eviction = sim.access_next()
        if needs_eviction:
            slot = my_policy(sim)   # pick slot 0…capacity-1
            sim.evict_and_insert(slot)
    """

    def __init__(self, capacity: int, recent_window: int = 200) -> None:
        if capacity < 2:
            raise ValueError("capacity must be ≥ 2")
        self.capacity: int = capacity

        # Slot array — fixed size, no reallocation
        self.slots: List[SlotInfo] = [SlotInfo() for _ in range(capacity)]

        # item_id → slot index  (O(1) lookup, kept consistent with slots)
        self._item_to_slot: dict[int, int] = {}

        # Free slot stack
        self._free_slots: list[int] = list(range(capacity))

        # Global tick (counts every access, hit or miss)
        self.tick: int = 0

        # Current trace
        self._trace: list[int] = []
        self._trace_pos: int = 0

        # Current pending request (set by access_next, cleared after insert)
        self.pending_item: int = -1

        # Statistics
        self.hits: int = 0
        self.misses: int = 0

        # Global frequency: item_id -> total accesses since episode start.
        # Long-term popularity signal — good for zipfian (static distribution).
        self._global_freq: dict[int, int] = {}

        # Windowed recent frequency: counts accesses in the last `recent_window`
        # ticks.  Short-term popularity signal — critical for temporal workloads
        # where the hot set shifts mid-episode.  An item hot in phase-1 but cold
        # in phase-2 has high global_freq but LOW recent_freq.  The agent learns
        # to evict it — which LFU and LRU both fail to do correctly.
        self.recent_window: int = recent_window
        self._recent_buf: list[int] = [-1] * recent_window   # circular buffer
        self._recent_pos: int = 0                             # write pointer
        self._recent_freq: dict[int, int] = {}                # item -> count in window

    # ── trace management ──────────────────────────────────────────────────────

    def load_trace(self, trace: list[int]) -> None:
        """Load an access trace and reset all state."""
        if len(trace) == 0:
            raise ValueError("trace must not be empty")
        self._trace = trace
        self.reset()

    def reset(self) -> None:
        """Reset cache state but keep the loaded trace."""
        for s in self.slots:
            s.clear()
        self._item_to_slot.clear()
        self._free_slots = list(range(self.capacity))
        self.tick = 0
        self._trace_pos = 0
        self.pending_item = -1
        self.hits = 0
        self.misses = 0
        self._global_freq = {}
        self._recent_buf  = [-1] * self.recent_window
        self._recent_pos  = 0
        self._recent_freq = {}

    # ── main interface ────────────────────────────────────────────────────────

    @property
    def done(self) -> bool:
        return self._trace_pos >= len(self._trace)

    @property
    def occupancy(self) -> int:
        return self.capacity - len(self._free_slots)

    @property
    def is_full(self) -> bool:
        return len(self._free_slots) == 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total > 0 else 0.0

    def access_next(self) -> Tuple[bool, bool]:
        """
        Process the next request in the trace.

        Returns
        -------
        hit            : True if the item was already in cache.
        needs_eviction : True if the cache is full and this was a miss.
                         The caller MUST call evict_and_insert(slot) before
                         calling access_next() again.
        """
        assert self._trace_pos < len(self._trace), "trace exhausted"
        assert self.pending_item == -1, (
            "evict_and_insert() must be called before the next access"
        )

        item_id = self._trace[self._trace_pos]
        self._trace_pos += 1
        self.tick += 1

        # Update global frequency — every access counted, hit or miss
        self._global_freq[item_id] = self._global_freq.get(item_id, 0) + 1

        # Update windowed recent frequency using circular buffer (O(1))
        # Step 1: evict the item that's falling out of the window
        evicted = self._recent_buf[self._recent_pos]
        if evicted != -1:
            c = self._recent_freq.get(evicted, 0) - 1
            if c <= 0:
                self._recent_freq.pop(evicted, None)
            else:
                self._recent_freq[evicted] = c
        # Step 2: add the new item into the window
        self._recent_buf[self._recent_pos] = item_id
        self._recent_freq[item_id] = self._recent_freq.get(item_id, 0) + 1
        self._recent_pos = (self._recent_pos + 1) % self.recent_window

        if item_id in self._item_to_slot:
            # ── HIT ──────────────────────────────────────────────────────────
            slot_idx = self._item_to_slot[item_id]
            s = self.slots[slot_idx]
            s.frequency += 1
            s.last_access_tick = self.tick
            self.hits += 1
            return True, False

        # ── MISS ─────────────────────────────────────────────────────────────
        self.misses += 1
        self.pending_item = item_id

        if self._free_slots:
            # Space available — insert immediately, no agent needed
            self._insert_pending()
            return False, False

        # Cache full — agent must decide which slot to evict
        return False, True

    def evict_and_insert(self, slot_idx: int) -> None:
        """
        Evict the item in `slot_idx` and insert the pending item.

        This is the ONLY method that modifies slots during an eviction.
        Called by the RL agent (or a baseline policy).
        """
        if not (0 <= slot_idx < self.capacity):
            raise ValueError(f"slot_idx {slot_idx} out of range [0, {self.capacity})")
        if self.pending_item == -1:
            raise RuntimeError("evict_and_insert called with no pending item")

        # Remove evicted item from lookup table
        evicted_id = self.slots[slot_idx].item_id
        if evicted_id != -1:
            self._item_to_slot.pop(evicted_id, None)

        # Write new item into slot
        s = self.slots[slot_idx]
        s.item_id = self.pending_item
        s.frequency = 1
        s.last_access_tick = self.tick
        s.insert_tick = self.tick

        # Register in lookup table
        self._item_to_slot[self.pending_item] = slot_idx
        self.pending_item = -1

    def _insert_pending(self) -> None:
        """Insert pending item into a free slot (no eviction needed)."""
        slot_idx = self._free_slots.pop()
        s = self.slots[slot_idx]
        s.item_id = self.pending_item
        s.frequency = 1
        s.last_access_tick = self.tick
        s.insert_tick = self.tick
        self._item_to_slot[self.pending_item] = slot_idx
        self.pending_item = -1

    # ── observation builder ───────────────────────────────────────────────────

    def get_state_array(self, requested_item: int) -> np.ndarray:
        """
        Build the flat feature vector used as the RL observation.

        Layout (capacity × 6 + 3 floats):
          Per slot [6]:
            0  recency_rank   normalised rank by last_access_tick (0=oldest, 1=newest)
            1  local_freq     normalised hit frequency within current cache window
            2  age            normalised ticks since insertion
            3  global_freq    normalised total accesses this episode (long-term popularity)
            4  recent_freq    normalised accesses in last `recent_window` ticks
                              ← NEW: short-term popularity signal for temporal adaptation
            5  valid          1.0 if occupied, 0.0 if empty

          Global [3]:
            0  req_in_cache      1.0 if requested_item is already cached
            1  req_recent_freq   normalised recent frequency of the requested item
                                 (how hot is this item RIGHT NOW, not historically?)
            2  fill_ratio        occupancy / capacity
        """
        n = self.capacity
        obs = np.zeros(n * 6 + 3, dtype=np.float32)

        if self.tick == 0:
            return obs

        # Gather per-slot raw values (empty slots → 0)
        last_access = np.array([s.last_access_tick for s in self.slots], dtype=np.float64)
        local_freqs = np.array([s.frequency        for s in self.slots], dtype=np.float64)
        valid       = np.array([1.0 if s.item_id != -1 else 0.0 for s in self.slots],
                               dtype=np.float32)

        ages = np.array(
            [(self.tick - s.insert_tick) if s.item_id != -1 else 0.0
             for s in self.slots],
            dtype=np.float64,
        )

        # Global frequency — normalised by max global freq seen this episode
        max_gf = max(self._global_freq.values()) if self._global_freq else 1
        global_freqs = np.array(
            [(self._global_freq.get(s.item_id, 0) / max_gf) if s.item_id != -1 else 0.0
             for s in self.slots],
            dtype=np.float32,
        )

        # Recent frequency — normalised by max recent freq in window
        max_rf = max(self._recent_freq.values()) if self._recent_freq else 1
        recent_freqs = np.array(
            [(self._recent_freq.get(s.item_id, 0) / max_rf) if s.item_id != -1 else 0.0
             for s in self.slots],
            dtype=np.float32,
        )

        occ_mask = valid > 0
        if occ_mask.any():
            max_lf  = local_freqs[occ_mask].max()
            max_age = ages[occ_mask].max()

            ranks = np.zeros(n, dtype=np.float64)
            occ_indices = np.where(occ_mask)[0]
            order = occ_indices[np.argsort(last_access[occ_indices])]
            for rank, idx in enumerate(order):
                ranks[idx] = rank / max(len(occ_indices) - 1, 1)

            norm_lfreq = np.where(occ_mask, local_freqs / (max_lf  + 1e-9), 0.0)
            norm_age   = np.where(occ_mask, ages         / (max_age + 1.0),  0.0)
        else:
            ranks      = np.zeros(n, dtype=np.float64)
            norm_lfreq = np.zeros(n, dtype=np.float64)
            norm_age   = np.zeros(n, dtype=np.float64)

        # Pack per-slot features (6 per slot)
        for i in range(n):
            base = i * 6
            obs[base + 0] = ranks[i]
            obs[base + 1] = norm_lfreq[i]
            obs[base + 2] = norm_age[i]
            obs[base + 3] = global_freqs[i]
            obs[base + 4] = recent_freqs[i]   # ← NEW
            obs[base + 5] = valid[i]

        # Global features
        global_base = n * 6
        obs[global_base + 0] = 1.0 if requested_item in self._item_to_slot else 0.0
        req_rf = self._recent_freq.get(requested_item, 0) / max_rf   # recent, not global
        obs[global_base + 1] = req_rf
        obs[global_base + 2] = self.occupancy / self.capacity

        return obs




# ──────────────────────────────────────────────────────────────────────────────
# Baseline eviction policies
# ──────────────────────────────────────────────────────────────────────────────

def policy_lru(sim: CacheSimulator) -> int:
    """Evict the Least Recently Used slot."""
    best_slot = -1
    best_tick = math.inf
    for i, s in enumerate(sim.slots):
        if s.item_id != -1 and s.last_access_tick < best_tick:
            best_tick = s.last_access_tick
            best_slot = i
    return best_slot


def policy_lfu(sim: CacheSimulator) -> int:
    """Evict the Least Frequently Used slot (tie-break: oldest)."""
    best_slot = -1
    best_freq = math.inf
    best_tick = math.inf
    for i, s in enumerate(sim.slots):
        if s.item_id != -1:
            if s.frequency < best_freq or (
                s.frequency == best_freq and s.last_access_tick < best_tick
            ):
                best_freq = s.frequency
                best_tick = s.last_access_tick
                best_slot = i
    return best_slot


def policy_random(sim: CacheSimulator) -> int:
    """Evict a uniformly random occupied slot."""
    occupied = [i for i, s in enumerate(sim.slots) if s.item_id != -1]
    return random.choice(occupied)


class ARCPolicy:
    """
    Adaptive Replacement Cache (ARC) as a stateful policy object.

    ARC tracks four lists:
      T1  — recently accessed once (LRU tier)
      T2  — accessed at least twice (LFU tier)
      B1  — ghost list for recently evicted T1 items
      B2  — ghost list for recently evicted T2 items

    The `__call__` interface matches the other policy functions.
    Note: ARC manages its own eviction targets independently from the
    simulator slots; it returns the slot index to evict.
    """

    def __init__(self, capacity: int, max_ghost: int = 0) -> None:
        self.capacity = capacity
        self.max_ghost = max_ghost if max_ghost > 0 else capacity * 4
        self.p: int = 0   # target size for T1

        # Ordered dicts used as ordered sets (value = slot_index or None for ghosts)
        self.T1: OrderedDict[int, int] = OrderedDict()  # item_id → slot_idx
        self.T2: OrderedDict[int, int] = OrderedDict()
        self.B1: OrderedDict[int, None] = OrderedDict()  # ghost, no slot
        self.B2: OrderedDict[int, None] = OrderedDict()

    def reset(self) -> None:
        self.p = 0
        self.T1.clear()
        self.T2.clear()
        self.B1.clear()
        self.B2.clear()

    def notify_hit(self, item_id: int, slot_idx: int) -> None:
        """Call this on every cache HIT so ARC can promote T1→T2."""
        if item_id in self.T1:
            del self.T1[item_id]
            self.T2[item_id] = slot_idx
        elif item_id in self.T2:
            # Move to MRU end of T2
            self.T2.move_to_end(item_id)

    def notify_insert(self, item_id: int, slot_idx: int, evicted_slot: Optional[int]) -> None:
        """
        Call after evict_and_insert().
        item_id    — newly inserted item
        evicted_slot — slot index that was freed (or None if free slot used)
        """
        # Figure out which item was evicted from that slot (for ghost tracking)
        # We don't have the evicted item_id here, so ARC's ghost bookkeeping
        # is handled inside __call__ before eviction.
        # Just register the new item in T1.
        self.T1[item_id] = slot_idx

    def __call__(self, sim: CacheSimulator) -> int:
        """Return the slot index to evict."""
        req = sim.pending_item

        # ARC adaptation step
        if req in self.B1:
            # Increase T1 target
            delta = max(1, len(self.B2) // max(len(self.B1), 1))
            self.p = min(self.p + delta, self.capacity)
        elif req in self.B2:
            # Increase T2 target
            delta = max(1, len(self.B1) // max(len(self.B2), 1))
            self.p = max(self.p - delta, 0)

        # Choose victim from T1 or T2
        slot_idx = self._replace(sim)

        # Update ghost lists: record evicted item
        evicted_id = sim.slots[slot_idx].item_id
        if evicted_id in self.T1:
            del self.T1[evicted_id]
            self._ghost_add(self.B1, evicted_id)
        elif evicted_id in self.T2:
            del self.T2[evicted_id]
            self._ghost_add(self.B2, evicted_id)

        # New item goes into T1 (will be promoted to T2 on next hit)
        return slot_idx

    def _replace(self, sim: CacheSimulator) -> int:
        """
        ARC replacement: prefer to evict from T1 if |T1| > p,
        otherwise evict from T2.
        """
        req = sim.pending_item

        use_T1 = (
            len(self.T1) > 0 and (
                len(self.T1) > self.p or
                (req in self.B2 and len(self.T1) == self.p)
            )
        )

        if use_T1 and self.T1:
            # Evict LRU from T1 (first item in OrderedDict)
            victim_id, slot_idx = next(iter(self.T1.items()))
            # Validate slot still holds this item (sim is source of truth)
            if (slot_idx < sim.capacity and
                    sim.slots[slot_idx].item_id == victim_id):
                return slot_idx
            # Slot mismatch — fall back to sim-level LRU
        elif self.T2:
            victim_id, slot_idx = next(iter(self.T2.items()))
            if (slot_idx < sim.capacity and
                    sim.slots[slot_idx].item_id == victim_id):
                return slot_idx

        # Fallback: sim-level LRU (always safe)
        return policy_lru(sim)

    @staticmethod
    def _ghost_add(ghost: OrderedDict, item_id: int) -> None:
        """Add to ghost list; evict oldest if over capacity."""
        ghost[item_id] = None
        if len(ghost) > 512:   # cap ghost list size
            ghost.popitem(last=False)