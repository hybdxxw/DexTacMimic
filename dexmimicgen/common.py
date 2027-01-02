"""Shared primitives, tactile encoders, normalizers, and loss functions for DexTacMimic."""

from __future__ import annotations

import math
import random
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

HISTORY = 3
PADS = 12
CHANNELS = 4
TOUCH_PAD_DIM = 12
TOUCH_EMBED_DIM = PADS * TOUCH_PAD_DIM  # 144
NUM_STAGES = 4

DEFAULT_HORIZONS: Dict[str, int] = {
    "TwoArmLiftTray": 750,
    "TwoArmBoxCleanup": 400,
    "TwoArmDrawerCleanup": 550,
    "TwoArmCanSortRandom": 450,
    "TwoArmPouring": 400,
    "TwoArmCoffee": 400,
    "TwoArmThreading": 400,
    "TwoArmTransport": 700,
    "TwoArmThreePieceAssembly": 600,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tactile_supervision_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Conditional tactile loss: BCE on contact presence + Smooth-L1 on active pads."""
    found = target[..., 0]
    presence = F.binary_cross_entropy_with_logits(logits[..., 0], found, reduction="none")
    load = F.smooth_l1_loss(logits[..., 1:].sigmoid(), target[..., 1:], beta=0.1, reduction="none").mean(dim=-1)
    cond_load = (load * found).sum(dim=-1) / found.sum(dim=-1).clamp_min(1.0)
    return (presence.mean(dim=-1) + cond_load).mean()


class FixedNormalizer(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("std", torch.ones(dim))

    def set_stats(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.mean.copy_(mean)
        self.std.copy_(std.clamp_min(1e-3))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z * self.std + self.mean


class SinusoidalTimeEmb(nn.Module):
    def __init__(self, dim: int = 64):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(half - 1, 1)
        )
        ang = t[:, None] * freqs[None, :] * 2.0 * math.pi
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, dim: int, cond_dim: int = 0, dropout: float = 0.05):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.film = nn.Linear(cond_dim, 2 * dim) if cond_dim > 0 else None

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.norm1(x)
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=-1)
            h = h * (1.0 + 0.2 * torch.tanh(gamma)) + 0.2 * beta
        h = self.fc1(F.silu(h))
        h = self.drop(F.silu(self.norm2(h)))
        h = self.fc2(h)
        return x + h


class WindowEncoder(nn.Module):
    """Causal temporal encoder over fixed observation window W."""

    def __init__(self, step_dim: int, win_len: int = 8, out_dim: int = 256):
        super().__init__()
        self.win_len = win_len
        self.step_proj = nn.Sequential(
            nn.Linear(step_dim, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
        )
        self.conv = nn.Sequential(
            nn.Conv1d(160, 160, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv1d(160, 96, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(96 * win_len + 160, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        h = self.step_proj(seq)
        c = self.conv(h.transpose(1, 2))
        flat = torch.cat([c.flatten(1), h[:, -1, :]], dim=-1)
        return self.out_proj(flat)


class FlowActionHead(nn.Module):
    """Conditional Flow-Matching (Rectified Flow) action chunk generator."""

    def __init__(self, cond_dim: int, chunk_len: int, act_dim: int, hidden: int = 384, n_blocks: int = 3):
        super().__init__()
        self.chunk_len = chunk_len
        self.act_dim = act_dim
        self.flat_act = chunk_len * act_dim
        self.t_emb = SinusoidalTimeEmb(64)
        self.cond_proj = nn.Sequential(
            nn.Linear(cond_dim + 64, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
        )
        self.in_proj = nn.Linear(self.flat_act, hidden)
        self.blocks = nn.ModuleList([ResBlock(hidden, cond_dim=hidden, dropout=0.05) for _ in range(n_blocks)])
        self.out_norm = nn.LayerNorm(hidden)
        self.out_fc = nn.Linear(hidden, self.flat_act)

    def velocity(self, a_tau: torch.Tensor, tau: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B = a_tau.shape[0]
        c = self.cond_proj(torch.cat([cond, self.t_emb(tau)], dim=-1))
        h = self.in_proj(a_tau.reshape(B, self.flat_act))
        for blk in self.blocks:
            h = blk(h, c)
        return self.out_fc(F.silu(self.out_norm(h))).reshape(B, self.chunk_len, self.act_dim)

    def flow_loss(self, a_target_n: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        B = a_target_n.shape[0]
        eps = torch.randn_like(a_target_n)
        tau = torch.rand(B, device=a_target_n.device, dtype=a_target_n.dtype)
        tau_b = tau[:, None, None]
        a_tau = (1.0 - tau_b) * eps + tau_b * a_target_n
        v_target = a_target_n - eps
        v_pred = self.velocity(a_tau, tau, cond)
        return F.mse_loss(v_pred, v_target)

    @torch.no_grad()
    def sample(
        self, cond: torch.Tensor, n_steps: int = 10, deterministic: bool = False, noise_scale: float = 0.35
    ) -> torch.Tensor:
        B = cond.shape[0]
        if deterministic:
            a = torch.zeros(B, self.chunk_len, self.act_dim, device=cond.device, dtype=cond.dtype)
        else:
            a = torch.randn(B, self.chunk_len, self.act_dim, device=cond.device, dtype=cond.dtype) * noise_scale
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t_val = torch.full((B,), (i + 0.5) * dt, device=cond.device, dtype=cond.dtype)
            v = self.velocity(a, t_val, cond)
            a = a + dt * v
        return a


class GatedBimanualTouchEncoder(nn.Module):
    """Context-gated 12-pad tactile encoder initialized near closed (bias = -4.0)."""

    def __init__(self, ctx_dim: int, enabled: bool = True, disable_gate: bool = False):
        super().__init__()
        self.enabled = enabled
        self.disable_gate = disable_gate
        self.pad_net = nn.Sequential(
            nn.Linear(HISTORY * CHANNELS, 24, bias=False),
            nn.SiLU(),
            nn.Linear(24, 12, bias=False),
        )
        self.gate = nn.Sequential(
            nn.Linear(ctx_dim + 1, 64),
            nn.SiLU(),
            nn.Linear(64, TOUCH_EMBED_DIM),
        )
        nn.init.constant_(self.gate[-1].bias, -4.0)

    def forward(self, tac_hist: torch.Tensor, ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.enabled:
            zeros = tac_hist.new_zeros(*tac_hist.shape[:2], TOUCH_EMBED_DIM)
            return zeros, zeros.new_zeros(*tac_hist.shape[:2], 1)
        B, W = tac_hist.shape[:2]
        x = tac_hist.transpose(-3, -2).reshape(B, W, PADS, HISTORY * CHANNELS)
        emb = self.pad_net(x).reshape(B, W, TOUCH_EMBED_DIM)
        if self.disable_gate:
            g = emb.new_ones(*emb.shape)
            return emb, g.mean(dim=-1, keepdim=True)
        active_frac = tac_hist[:, :, -1, :, 0].mean(dim=-1, keepdim=True)
        g = torch.sigmoid(self.gate(torch.cat([ctx, active_frac], dim=-1)))
        return emb * g, g.mean(dim=-1, keepdim=True)


class DilatedConvRes1D(nn.Module):
    """Full-resolution dilated 1D residual block with GroupNorm and optional FiLM."""

    def __init__(self, channels: int, dilation: int = 1, cond_dim: int = 0, dropout: float = 0.05):
        super().__init__()
        self.gn1 = nn.GroupNorm(8, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation)
        self.gn2 = nn.GroupNorm(8, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size=3, padding=1, dilation=1)
        self.drop = nn.Dropout(dropout)
        self.film = nn.Linear(cond_dim, 2 * channels) if cond_dim > 0 else None

    def forward(self, x: torch.Tensor, cond: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.gn1(x)
        if self.film is not None and cond is not None:
            gamma, beta = self.film(cond).chunk(2, dim=-1)
            h = h * (1.0 + 0.20 * torch.tanh(gamma[:, :, None])) + 0.20 * beta[:, :, None]
        h = self.conv1(F.silu(h))
        h = self.drop(F.silu(self.gn2(h)))
        h = self.conv2(h)
        return x + h


class OrderedTemporalReadout(nn.Module):
    """Full-resolution ordered temporal readout."""

    def __init__(self, in_ch: int, compress_ch: int = 80, win_len: int = 8, out_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv1d(in_ch, compress_ch, kernel_size=3, padding=1),
            nn.SiLU(),
        )
        self.fc = nn.Sequential(
            nn.Linear(compress_ch * win_len + in_ch, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, seq: torch.Tensor) -> torch.Tensor:
        c = self.proj(seq)
        flat = torch.cat([c.flatten(1), seq[:, :, -1]], dim=-1)
        return self.fc(flat)
