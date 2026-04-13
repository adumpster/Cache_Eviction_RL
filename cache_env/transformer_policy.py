"""
transformer_policy.py
─────────────────────
Permutation-equivariant Transformer policy for cache slot eviction.

Why a Transformer beats a flat MLP here
─────────────────────────────────────────
A flat MLP sees all 32 slots concatenated into one 195-dim vector.
It learns separate weights for every slot position, so it has to learn
from scratch that "slot 7 being cold" and "slot 12 being cold" are the
same thing. This fights the architecture.

A Transformer processes each slot with SHARED weights (equivariance),
then uses self-attention so slots compare themselves to each other.
The network learns ONE universal "how evictable is this slot?" function
applied identically to all slots. Much faster convergence, better
generalisation.

Architecture
────────────
  SlotEmbedder  : Linear(6 → d_model) per slot, shared weights
  TransformerEncoder: 2 layers of multi-head self-attention
  QHead         : Linear(d_model → 1) per slot → 32 Q-values
  GlobalContext : appends 3 global features to each slot embedding

Integration with SB3
────────────────────
Subclasses DQNPolicy and overrides _build() to swap in the
Transformer Q-network.  The rest of SB3's DQN training loop
(replay buffer, TD target, exploration) is unchanged.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import numpy as np
from typing import Any, Dict, List, Optional, Tuple, Type, Union

from stable_baselines3.dqn.policies import DQNPolicy
from stable_baselines3.common.type_aliases import PyTorchObs
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
import gymnasium as gym


# ──────────────────────────────────────────────────────────────────────────────
# Core Transformer Q-network
# ──────────────────────────────────────────────────────────────────────────────

class TransformerQNetwork(nn.Module):
    """
    Permutation-equivariant Q-network for cache eviction.

    Parameters
    ----------
    capacity    : Number of cache slots (= action space size).
    slot_feats  : Features per slot (6 in current observation).
    global_feats: Number of global features appended to each slot (3).
    d_model     : Transformer embedding dimension.
    n_heads     : Number of attention heads.
    n_layers    : Number of Transformer encoder layers.
    d_ff        : Feed-forward hidden dimension inside Transformer.
    """

    def __init__(
        self,
        capacity:     int = 32,
        slot_feats:   int = 6,
        global_feats: int = 3,
        d_model:      int = 64,
        n_heads:      int = 4,
        n_layers:     int = 2,
        d_ff:         int = 128,
    ) -> None:
        super().__init__()
        self.capacity     = capacity
        self.slot_feats   = slot_feats
        self.global_feats = global_feats
        self.d_model      = d_model

        # Embed each slot's features + global context into d_model dimensions.
        # Same linear layer applied to every slot (shared weights = equivariance).
        self.slot_embed = nn.Sequential(
            nn.Linear(slot_feats + global_feats, d_model),
            nn.ReLU(),
            nn.Linear(d_model, d_model),
        )

        # Transformer encoder: slots attend to each other
        encoder_layer = nn.TransformerEncoderLayer(
            d_model         = d_model,
            nhead           = n_heads,
            dim_feedforward = d_ff,
            dropout         = 0.0,
            batch_first     = True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers = n_layers,
        )

        # Per-slot Q-value head — outputs one scalar per slot
        self.q_head = nn.Linear(d_model, 1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        obs : (batch, capacity * slot_feats + global_feats)

        Returns
        -------
        q_values : (batch, capacity)
        """
        batch = obs.shape[0]
        n     = self.capacity
        sf    = self.slot_feats
        gf    = self.global_feats

        slot_part   = obs[:, : n * sf]
        global_part = obs[:, n * sf : n * sf + gf]

        slots            = slot_part.view(batch, n, sf)
        global_expanded  = global_part.unsqueeze(1).expand(-1, n, -1)
        x = torch.cat([slots, global_expanded], dim=-1)

        x = self.slot_embed(x)
        x = self.transformer(x)
        q = self.q_head(x).squeeze(-1)

        # Mask empty slots so agent never picks them
        valid = slots[:, :, 5]
        q = q.masked_fill(valid < 0.5, -1e9)
        return q

    # ── SB3 interface methods ─────────────────────────────────────────────────
    # SB3's DQNPolicy expects q_net and q_net_target to have these two methods.
    # TransformerQNetwork is a plain nn.Module, so we add them explicitly.

    def set_training_mode(self, mode: bool) -> None:
        """Called by SB3 to toggle train/eval mode on the Q-networks."""
        self.train(mode)

    def _predict(self, obs: torch.Tensor, deterministic: bool = True) -> torch.Tensor:
        """Called by SB3 during action sampling. Returns argmax action."""
        q_values = self.forward(obs)
        return q_values.argmax(dim=1).reshape(-1)


# ──────────────────────────────────────────────────────────────────────────────
# SB3-compatible policy wrapper
# ──────────────────────────────────────────────────────────────────────────────

class TransformerCachePolicy(DQNPolicy):
    """
    Drop-in replacement for SB3's DQNPolicy that uses TransformerQNetwork.

    Pass as policy= argument to DQN constructor:
        model = DQN(policy=TransformerCachePolicy, env=env, ...)

    Extra kwargs (pass via policy_kwargs):
        capacity     : int  — cache size, must match env
        slot_feats   : int  — features per slot (default 6)
        global_feats : int  — global features (default 3)
        d_model      : int  — Transformer embedding dim (default 64)
        n_heads      : int  — attention heads (default 4)
        n_layers     : int  — Transformer layers (default 2)
        d_ff         : int  — feed-forward dim (default 128)
    """

    def __init__(
        self,
        observation_space: gym.Space,
        action_space:      gym.Space,
        lr_schedule,
        capacity:     int = 32,
        slot_feats:   int = 6,
        global_feats: int = 3,
        d_model:      int = 64,
        n_heads:      int = 4,
        n_layers:     int = 2,
        d_ff:         int = 128,
        **kwargs,
    ) -> None:
        # Store transformer params before super().__init__ calls _build()
        self._capacity     = capacity
        self._slot_feats   = slot_feats
        self._global_feats = global_feats
        self._d_model      = d_model
        self._n_heads      = n_heads
        self._n_layers     = n_layers
        self._d_ff         = d_ff

        # Remove net_arch if passed — we define our own architecture
        kwargs.pop("net_arch", None)

        super().__init__(
            observation_space,
            action_space,
            lr_schedule,
            **kwargs,
        )

    def make_q_net(self) -> TransformerQNetwork:
        """Called by DQNPolicy._build() to construct the Q-network."""
        return TransformerQNetwork(
            capacity     = self._capacity,
            slot_feats   = self._slot_feats,
            global_feats = self._global_feats,
            d_model      = self._d_model,
            n_heads      = self._n_heads,
            n_layers     = self._n_layers,
            d_ff         = self._d_ff,
        )