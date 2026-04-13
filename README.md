# NeuroCache

Deep Reinforcement Learning for cache eviction policy optimisation.
**CS Term Project — Aman Raj / 240102010**

---

## Project structure

```
neurocache/
├── cache_env/
│   ├── __init__.py
│   ├── cache_simulator.py   # Core O(1) cache + baseline policies (LRU, LFU, ARC, Random)
│   ├── trace_generator.py   # Synthetic workload traces (Uniform, Zipfian, Temporal, Scan)
│   └── gym_env.py           # Gymnasium-compatible RL environment (NeuroCacheEnv)
├── train.py                 # SB3 DQN training pipeline
├── benchmark.py             # Policy comparison table across workloads
├── tests/
│   └── test_simulator.py    # Correctness test suite (pytest)
└── requirements.txt
```

---

## Quickstart

```bash
# Install dependencies
pip install -r requirements.txt

# Verify correctness first
pytest tests/ -v

# Train (default: 3M steps, mixed workload, capacity=64)
python train.py

# Train with custom config
python train.py --capacity 32 --workload zipfian --timesteps 1_000_000

# Benchmark trained model against baselines
python benchmark.py --model models/best_model.zip

# Watch TensorBoard
tensorboard --logdir logs/
```

---

## MDP formulation

| Component | Definition |
|-----------|-----------|
| **State** | Per-slot features (recency rank, frequency, age, item hash, valid flag) × capacity + 3 global features |
| **Action** | Discrete slot index to evict (0 … capacity−1) |
| **Reward** | −1 on every eviction decision (all decisions follow a miss) |
| **Episode** | One synthetic trace; terminates when trace is exhausted |

**Why −1 only (no +1 on hits)?**  
The agent only controls eviction decisions — it never takes an action on a hit.
Rewarding hits inside `step()` would conflate the agent's credit with the
background hit stream.  The hit-rate improvement is instead observable via the
*frequency* of `step()` calls per episode: a better policy needs fewer evictions
to serve the same trace, so the episode terminates with fewer total `step()` calls.

---

## Observation layout

`obs = float32 array of shape (capacity × 5 + 3,)`

```
slot i features  (i = 0 … capacity-1):
  [i*5 + 0]  recency_rank   normalised rank by last_access_tick  (0=oldest, 1=newest)
  [i*5 + 1]  frequency      normalised by max frequency in cache
  [i*5 + 2]  age            normalised ticks since insertion
  [i*5 + 3]  item_hash      stable fingerprint in [0,1]
  [i*5 + 4]  valid          1.0 if occupied, 0.0 if empty

global (last 3):
  [-3]  req_in_cache   1.0 if requested item is a hit
  [-2]  req_freq       normalised frequency of requested item (0 if not in cache)
  [-1]  fill_ratio     occupancy / capacity
```

---

## Baselines implemented

| Policy | File | Notes |
|--------|------|-------|
| LRU    | `cache_simulator.py` | Evict least recently used |
| LFU    | `cache_simulator.py` | Evict least frequently used (tie-break: oldest) |
| ARC    | `cache_simulator.py` | Adaptive T1/T2/B1/B2 ghost lists |
| Random | `cache_simulator.py` | Uniform random eviction |

---

## Design principles

1. **No segfaults**: Pure Python — no C extensions, no raw pointers.
2. **O(1) all operations**: `dict` for item→slot lookup; slot array for O(1) slot access.
3. **Clean MDP separation**: The simulator contains zero eviction logic. The agent is the sole decision-maker.
4. **Fresh trace per episode**: `MixedTraceEnv` regenerates the trace on every `reset()` to force generalisation.
5. **Safe action handling**: Actions pointing to empty slots are silently redirected to the LRU slot — training never crashes.
