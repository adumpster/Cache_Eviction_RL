"""
train.py
────────
SB3 DQN training pipeline for NeuroCache.

Run
───
  python train.py                        # default config
  python train.py --capacity 32          # smaller cache
  python train.py --workload zipfian     # single workload
  python train.py --timesteps 5_000_000  # longer training

What this script does
─────────────────────
1.  Creates a vectorised NeuroCacheEnv (n_envs parallel workers).
2.  Wraps it with a HitRateCallback that logs per-episode hit rate
    to TensorBoard and prints a rolling summary.
3.  Trains a DQN agent with a tuned MLP policy.
4.  Saves the final model as `models/neurocache_dqn.zip`.
5.  Exports the policy network as TorchScript for C++ inference
    (optional, requires PyTorch).
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# ── Dependency check ──────────────────────────────────────────────────────────
try:
    import gymnasium as gym
    from stable_baselines3 import DQN
    from stable_baselines3.common.callbacks import BaseCallback, EvalCallback
    from stable_baselines3.common.env_util import make_vec_env
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import SubprocVecEnv, VecMonitor
except ImportError as e:
    sys.exit(
        f"Missing dependency: {e}\n"
        "Install via: pip install stable-baselines3 gymnasium torch"
    )

from cache_env import NeuroCacheEnv

# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train NeuroCache DQN agent")
    p.add_argument("--capacity",    type=int,   default=32)
    p.add_argument("--n_items",     type=int,   default=150)
    p.add_argument("--trace_len",   type=int,   default=2_000)
    p.add_argument("--workload",    type=str,   default="hard",
                   choices=["uniform", "zipfian", "temporal", "scan_heavy",
                            "mixed", "hard"])
    p.add_argument("--timesteps",   type=int,   default=5_000_000)
    p.add_argument("--n_envs",      type=int,   default=4)
    p.add_argument("--lr",          type=float, default=1e-4)
    p.add_argument("--batch_size",  type=int,   default=256)
    p.add_argument("--buffer_size", type=int,   default=100_000)
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--log_dir",     type=str,   default="logs/")
    p.add_argument("--model_dir",   type=str,   default="models/")
    p.add_argument("--dueling",     action="store_true", default=True,
                   help="Use Dueling DQN architecture (default: on)")
    p.add_argument("--no_dueling",  dest="dueling", action="store_false")
    p.add_argument("--curriculum",  action="store_true",
                   help="Curriculum: train zipfian first, then mixed")
    p.add_argument("--transformer", action="store_true",
                   help="Use Transformer slot-encoder policy instead of flat MLP")
    p.add_argument("--per",         action="store_true",
                   help="Use Prioritized Experience Replay")
    p.add_argument("--per_alpha",   type=float, default=0.6)
    p.add_argument("--per_beta",    type=float, default=0.4)
    p.add_argument("--export_ts",   action="store_true",
                   help="Export TorchScript model after training")
    return p.parse_args()


# ──────────────────────────────────────────────────────────────────────────────
# Callback: log hit rate to TensorBoard
# ──────────────────────────────────────────────────────────────────────────────

class HitRateCallback(BaseCallback):
    """
    Logs per-episode hit rate (from info dict) to TensorBoard.
    Also prints a rolling average every `print_freq` episodes.
    """

    def __init__(self, print_freq: int = 50, verbose: int = 0) -> None:
        super().__init__(verbose)
        self.print_freq = print_freq
        self._hit_rates: list[float] = []
        self._ep_count = 0

    def _on_step(self) -> bool:
        # SB3 stores info dicts in self.locals["infos"] (list, one per env)
        for info in self.locals.get("infos", []):
            if "hit_rate" in info and info.get("tick", 0) > 0:
                hr = info["hit_rate"]
                self._hit_rates.append(hr)
                self._ep_count += 1
                self.logger.record("rollout/hit_rate", hr)

        if self._ep_count % self.print_freq == 0 and self._hit_rates:
            recent = self._hit_rates[-self.print_freq:]
            avg_hr = np.mean(recent)
            print(
                f"  [ep {self._ep_count:6d}] "
                f"avg_hit_rate(last {self.print_freq})={avg_hr:.4f}  "
                f"timesteps={self.num_timesteps:,}"
            )
        return True  # continue training


# ──────────────────────────────────────────────────────────────────────────────
# Environment factory (used by make_vec_env)
# ──────────────────────────────────────────────────────────────────────────────

def _make_env_fn(rank: int, args: argparse.Namespace):
    def _init():
        env = NeuroCacheEnv(
            capacity   = args.capacity,
            n_items    = args.n_items,
            trace_len  = args.trace_len,
            workload   = args.workload,
            seed       = args.seed + rank,
        )
        env = Monitor(env)
        return env
    return _init


# ──────────────────────────────────────────────────────────────────────────────
# DQN hyperparameters
# ──────────────────────────────────────────────────────────────────────────────

def build_dqn(env, args: argparse.Namespace) -> DQN:
    """
    Constructs the DQN model.

    With --transformer: uses TransformerCachePolicy — a permutation-equivariant
    architecture that processes each cache slot with shared weights and uses
    self-attention to let slots compare themselves to each other.

    Without --transformer: standard flat MLP (256×256).
    """
    if args.transformer:
        try:
            from cache_env.transformer_policy import TransformerCachePolicy
            policy     = TransformerCachePolicy
            policy_kwargs = dict(
                capacity     = args.capacity,
                slot_feats   = 6,
                global_feats = 3,
                d_model      = 64,
                n_heads      = 4,
                n_layers      = 2,
                d_ff         = 128,
            )
            print("  [Transformer] Permutation-equivariant slot encoder enabled")
            print(f"    d_model={policy_kwargs['d_model']}  "
                  f"n_heads={policy_kwargs['n_heads']}  "
                  f"n_layers={policy_kwargs['n_layers']}")
        except Exception as e:
            print(f"  [WARN] Transformer policy failed ({e}), using MLP")
            policy        = "MlpPolicy"
            policy_kwargs = dict(net_arch=[256, 256])
    else:
        policy        = "MlpPolicy"
        policy_kwargs = dict(net_arch=[256, 256])

    per_kwargs = {}
    if args.per:
        try:
            from cache_env.per_buffer import PrioritizedReplayBuffer
            per_kwargs = dict(
                replay_buffer_class  = PrioritizedReplayBuffer,
                replay_buffer_kwargs = dict(
                    alpha      = args.per_alpha,
                    beta_start = args.per_beta,
                    beta_steps = args.timesteps // 4,
                    eps        = 1e-6,
                ),
            )
            print(f"  [PER] α={args.per_alpha}  β_start={args.per_beta}")
        except Exception as e:
            print(f"  [WARN] PER failed ({e}), using uniform replay")

    return DQN(
        policy                 = policy,
        env                    = env,
        learning_rate          = args.lr,
        buffer_size            = args.buffer_size,
        learning_starts        = 10_000,
        batch_size             = args.batch_size,
        tau                    = 1.0,
        gamma                  = 0.99,
        train_freq             = 4,
        gradient_steps         = 1,
        target_update_interval = 2_000,
        exploration_fraction   = 0.4,
        exploration_initial_eps= 1.0,
        exploration_final_eps  = 0.05,
        policy_kwargs          = policy_kwargs,
        tensorboard_log        = args.log_dir,
        seed                   = args.seed,
        verbose                = 1,
        **per_kwargs,
    )


# ──────────────────────────────────────────────────────────────────────────────
# TorchScript export
# ──────────────────────────────────────────────────────────────────────────────

def export_torchscript(model: DQN, path: str) -> None:
    """
    Export the Q-network as a TorchScript .pt file for C++ inference.

    The exported model accepts a float32 tensor of shape (obs_dim,)
    and returns Q-values of shape (capacity,).
    """
    try:
        import torch

        q_net = model.q_net.eval()
        obs_dim = model.observation_space.shape[0]
        dummy = torch.zeros(1, obs_dim, dtype=torch.float32)
        scripted = torch.jit.trace(q_net, dummy)
        scripted.save(path)
        print(f"  TorchScript model exported → {path}")
    except Exception as e:
        print(f"  [WARN] TorchScript export failed: {e}")


# ──────────────────────────────────────────────────────────────────────────────
# Evaluation helper
# ──────────────────────────────────────────────────────────────────────────────

def quick_eval(model: DQN, args: argparse.Namespace, n_episodes: int = 20) -> dict:
    """
    Run n_episodes greedy episodes and return average hit rates.

    All policies (DQN, LRU, LFU) run on the exact same trace per episode.
    DQN is driven through CacheSimulator directly — same loop as baselines —
    so there is no trace mismatch.
    """
    from cache_env.cache_simulator import CacheSimulator, policy_lru, policy_lfu
    from cache_env.trace_generator import generate_trace

    results = {"dqn": [], "lru": [], "lfu": []}

    for ep in range(n_episodes):
        # One shared trace per episode — all policies see identical accesses
        trace = generate_trace(
            n_items   = args.n_items,
            trace_len = args.trace_len,
            workload  = args.workload,
            seed      = 9999 + ep,
        )

        # ── DQN — drive simulator directly, no NeuroCacheEnv ─────────────────
        sim = CacheSimulator(args.capacity)
        sim.load_trace(trace)
        while not sim.done:
            _, evict = sim.access_next()
            if not evict:
                continue
            obs  = sim.get_state_array(sim.pending_item)
            slot = int(model.predict(obs, deterministic=True)[0])
            if sim.slots[slot].item_id == -1:   # safety: empty slot → LRU
                best_slot, best_tick = 0, float("inf")
                for i, s in enumerate(sim.slots):
                    if s.item_id != -1 and s.last_access_tick < best_tick:
                        best_tick = s.last_access_tick
                        best_slot = i
                slot = best_slot
            sim.evict_and_insert(slot)
        results["dqn"].append(sim.hit_rate)

        # ── LRU ───────────────────────────────────────────────────────────────
        sim = CacheSimulator(args.capacity)
        sim.load_trace(trace)
        while not sim.done:
            _, evict = sim.access_next()
            if evict:
                sim.evict_and_insert(policy_lru(sim))
        results["lru"].append(sim.hit_rate)

        # ── LFU ───────────────────────────────────────────────────────────────
        sim = CacheSimulator(args.capacity)
        sim.load_trace(trace)
        while not sim.done:
            _, evict = sim.access_next()
            if evict:
                sim.evict_and_insert(policy_lfu(sim))
        results["lfu"].append(sim.hit_rate)

    return {k: float(np.mean(v)) for k, v in results.items()}


# ──────────────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────────────

def main() -> None:
    args = parse_args()
    Path(args.log_dir).mkdir(parents=True, exist_ok=True)
    Path(args.model_dir).mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("  NeuroCache — DQN Training")
    print("=" * 60)
    print(f"  capacity={args.capacity}  n_items={args.n_items}")
    print(f"  trace_len={args.trace_len}  workload={args.workload}")
    print(f"  timesteps={args.timesteps:,}  n_envs={args.n_envs}")
    print("=" * 60)

    # Vectorised environment
    vec_env = SubprocVecEnv(
        [_make_env_fn(i, args) for i in range(args.n_envs)]
    )
    vec_env = VecMonitor(vec_env)

    eval_env = Monitor(NeuroCacheEnv(
        capacity=args.capacity, n_items=args.n_items,
        trace_len=args.trace_len,
        workload="zipfian" if args.curriculum else args.workload,
        seed=0,
    ))

    model = build_dqn(vec_env, args)
    hit_rate_cb = HitRateCallback(print_freq=50)
    eval_cb = EvalCallback(
        eval_env,
        best_model_save_path = args.model_dir,
        log_path             = args.log_dir,
        eval_freq            = max(args.timesteps // 20, 10_000),
        n_eval_episodes      = 10,
        deterministic        = True,
        verbose              = 0,
    )

    t0 = time.time()

    if args.curriculum:
        # ── Curriculum: phase 1 = zipfian, phase 2 = hard ─────────────────────
        # Phase 1 (40%): learn frequency-based eviction on clean zipfian signal.
        # Phase 2 (60%): switch to hard (zipfian+temporal+scan, no uniform noise).
        #
        # IMPORTANT: reset exploration in phase 2.
        # With reset_num_timesteps=False, epsilon has already decayed to ~0.05
        # by phase 2. The agent can't explore the new workload patterns.
        # We manually reset epsilon to 0.3 so it can adapt without full cold start.
        phase1_steps = int(args.timesteps * 0.4)
        phase2_steps = args.timesteps - phase1_steps

        print(f"\n  [Curriculum] Phase 1: zipfian  ({phase1_steps:,} steps)")
        phase1_envs = SubprocVecEnv([
            _make_env_fn(i, argparse.Namespace(**{**vars(args), "workload": "zipfian"}))
            for i in range(args.n_envs)
        ])
        phase1_envs = VecMonitor(phase1_envs)
        model.set_env(phase1_envs)
        model.learn(
            total_timesteps     = phase1_steps,
            callback            = [hit_rate_cb, eval_cb],
            tb_log_name         = "DQN_phase1_zipfian",
            reset_num_timesteps = True,
        )
        phase1_envs.close()
        print(f"  [Curriculum] Phase 1 complete. Switching to {args.workload}.\n")

        # Reset exploration so agent can discover temporal/scan patterns
        model.exploration_rate = 0.3
        model.exploration_schedule = lambda progress: max(
            0.05, 0.3 * (1.0 - progress)
        )

        print(f"  [Curriculum] Phase 2: {args.workload}  ({phase2_steps:,} steps)")
        model.set_env(vec_env)
        model.learn(
            total_timesteps     = phase2_steps,
            callback            = [hit_rate_cb, eval_cb],
            tb_log_name         = f"DQN_phase2_{args.workload}",
            reset_num_timesteps = False,
        )
    else:
        print("\n  Training…  (Ctrl-C to stop early)\n")
        try:
            model.learn(
                total_timesteps     = args.timesteps,
                callback            = [hit_rate_cb, eval_cb],
                tb_log_name         = "DQN_NeuroCache",
                reset_num_timesteps = True,
            )
        except KeyboardInterrupt:
            print("\n  [interrupted] saving current model…")

    elapsed = time.time() - t0
    print(f"\n  Training complete in {elapsed/60:.1f} min")

    # Save final model
    final_path = os.path.join(args.model_dir, "neurocache_dqn_final")
    model.save(final_path)
    print(f"  Model saved → {final_path}.zip")

    # Quick evaluation
    print("\n  Running quick evaluation (20 episodes)…")
    metrics = quick_eval(model, args)
    print(f"\n  ┌─────────────────────────────────┐")
    print(f"  │  Policy     │  Avg Hit Rate      │")
    print(f"  ├─────────────────────────────────┤")
    for policy, hr in metrics.items():
        print(f"  │  {policy:<10} │  {hr:.4f}            │")
    print(f"  └─────────────────────────────────┘")

    # Optional TorchScript export
    if args.export_ts:
        ts_path = os.path.join(args.model_dir, "neurocache_dqn.pt")
        export_torchscript(model, ts_path)

    vec_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()