"""DexTacMimic-ACT: Plugging Hierarchical Touch World Modeling (L1-L3) +
Context-Gated 12-Pad Touch + Bidirectional Stop-Gradient + Zero-Init Residual FiLM
directly onto DexArena's official 256x256 ACTImageLatestPolicy.

Supports three matched arms on identical official data/hyperparameters:
  - dextac_act   : Full DexTacMimic-ACT (12-pad touch + L1-L3 TWM + occlusion belief + FiLM)
  - dextac_act_v : Vision-only ablation (L1-L3 hierarchy + occlusion belief + FiLM, no touch)
  - act_occaug   : Official ACTImageLatestPolicy trained with identical occlusion augmentation
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import random
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

DEXARENA_ROOT = os.environ.get("DEXARENA_ROOT", str(Path(__file__).resolve().parents[2] / "DexArena"))
# Ensure DexArena root is on sys.path so DexArena/train/train_ACT.py resolves cleanly
sys.path = [DEXARENA_ROOT] + [p for p in sys.path if p != DEXARENA_ROOT]

from train import train_ACT as TA


# ---------------------------------------------------------------------------
# 1. DexTacMimic Modular Components (100% faithful to Method Section 3)
# ---------------------------------------------------------------------------

class ContextGatedTouch12(nn.Module):
    """Bias-free 12-pad tactile encoder with context-dependent soft gating (init bias -4.0)."""

    def __init__(self, ctx_dim: int, pad_dim: int = 12, init_bias: float = -4.0):
        super().__init__()
        self.pad_dim = pad_dim
        self.out_dim = 12 * pad_dim  # 144-D
        self.pad_mlp = nn.Sequential(
            nn.Linear(3 * 4, 24, bias=False),
            nn.SiLU(),
            nn.Linear(24, pad_dim, bias=False),
        )
        self.gate_mlp = nn.Sequential(
            nn.Linear(ctx_dim + 1, 64),
            nn.SiLU(),
            nn.Linear(64, self.out_dim),
        )
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.constant_(self.gate_mlp[-1].bias, float(init_bias))

    def forward(self, tac: torch.Tensor, ctx: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # tac: (..., 3, 12, 4), ctx: (..., ctx_dim)
        lead = tac.shape[:-3]
        x = tac.permute(*range(len(lead)), -2, -3, -1).reshape(*lead, 12, 12)
        raw = self.pad_mlp(x).reshape(*lead, self.out_dim)
        rho = tac[..., -1, :, 0].mean(dim=-1, keepdim=True)  # active contact fraction
        g = torch.sigmoid(self.gate_mlp(torch.cat([ctx, rho], dim=-1)))
        return g * raw, g.mean(dim=-1)


def _init_gru_update_bias(gru: nn.GRU, update_bias: float) -> None:
    """Initialize hidden-to-hidden GRU update-gate (z) bias monotonically across L1/L2/L3."""
    h = gru.hidden_size
    with torch.no_grad():
        gru.bias_hh_l0[h : 2 * h].fill_(float(update_bias))


class DexTacMimicACTPolicy(nn.Module):
    """Official ACTImageLatestPolicy augmented with DexTacMimic's decoupled TWM hierarchy."""

    def __init__(
        self,
        act_config: Dict[str, Any],
        use_tactile: bool = True,
        use_hierarchy: bool = True,
        d_pyr: int = 256,
        d_macro: int = 64,
        lambda_film: float = 0.25,
    ):
        super().__init__()
        self.act_config = dict(act_config)
        self.use_tactile = bool(use_tactile)
        self.use_hierarchy = bool(use_hierarchy)
        self.d_pyr = int(d_pyr)
        self.d_macro = int(d_macro)
        self.lambda_film = float(lambda_film)

        self.act = TA.ACTImageLatestPolicy(**act_config)
        self.state_dim = self.act.state_dim
        self.action_dim = self.act.action_dim
        self.camera_names = self.act.camera_names
        self.image_sizes = self.act.image_sizes
        self.chunk_size = self.act.chunk_size
        self.hidden_dim = self.act.hidden_dim  # 256 = d_vis

        # Policy-side context-gated touch residual (zero-init projection -> identity at step 0)
        ctx_gate_dim = self.state_dim + self.hidden_dim + 2
        if self.use_tactile:
            self.touch_pi = ContextGatedTouch12(ctx_gate_dim, pad_dim=12, init_bias=-4.0)
            self.touch_pi_proj = nn.Linear(self.touch_pi.out_dim, self.hidden_dim)
            nn.init.zeros_(self.touch_pi_proj.weight)
            nn.init.zeros_(self.touch_pi_proj.bias)
        else:
            self.touch_pi = None
            self.touch_pi_proj = None

        if self.use_hierarchy:
            if self.use_tactile:
                self.touch_wm = ContextGatedTouch12(ctx_gate_dim, pad_dim=12, init_bias=-4.0)
                wm_in = self.state_dim + self.hidden_dim + 2 + self.touch_wm.out_dim
            else:
                self.touch_wm = None
                wm_in = self.state_dim + self.hidden_dim + 2

            self.wm_stem = nn.Sequential(
                nn.Linear(wm_in, d_pyr),
                nn.LayerNorm(d_pyr),
                nn.SiLU(),
            )
            # 3-level causal GRU hierarchy with monotonic update-gate biases (0.0, +0.5, +1.0)
            self.gru_l1 = nn.GRU(d_pyr, d_pyr, batch_first=True)
            self.ln_l1 = nn.LayerNorm(d_pyr)
            _init_gru_update_bias(self.gru_l1, 0.0)

            self.gru_l2 = nn.GRU(d_pyr, d_pyr, batch_first=True)
            self.ln_l2 = nn.LayerNorm(d_pyr)
            _init_gru_update_bias(self.gru_l2, 0.5)

            self.f_occ = nn.Sequential(
                nn.Linear(d_pyr, d_pyr),
                nn.SiLU(),
                nn.Linear(d_pyr, self.hidden_dim),
            )
            nn.init.zeros_(self.f_occ[-1].weight)
            nn.init.zeros_(self.f_occ[-1].bias)

            self.f_phase = nn.Linear(d_pyr, 6)  # 4 stage logits + 1 hold logit + 1 slip logit

            l3_in = d_pyr + self.state_dim + self.hidden_dim + 6
            self.l3_proj = nn.Sequential(
                nn.Linear(l3_in, d_pyr),
                nn.LayerNorm(d_pyr),
                nn.SiLU(),
            )
            self.gru_l3 = nn.GRU(d_pyr, d_pyr, batch_first=True)
            self.ln_l3 = nn.LayerNorm(d_pyr)
            _init_gru_update_bias(self.gru_l3, 1.0)

            self.f_subgoal = nn.Linear(d_pyr, self.state_dim)
            self.f_macro = nn.Linear(d_pyr, d_macro)

            # L1 Step-Level Touch World Model residual head
            twm_in = d_pyr + self.state_dim + self.hidden_dim + self.action_dim
            twm_out = self.state_dim + self.hidden_dim + (12 * 4 if self.use_tactile else 0)
            self.f_twm = nn.Sequential(
                nn.Linear(twm_in, d_pyr),
                nn.SiLU(),
                nn.Linear(d_pyr, twm_out),
            )
            nn.init.zeros_(self.f_twm[-1].weight)
            nn.init.zeros_(self.f_twm[-1].bias)

            # Zero-initialized residual FiLM conditioning ACT context from detached hierarchy
            c_dim = d_pyr + 6 + self.state_dim + d_macro
            self.film = nn.Sequential(
                nn.Linear(c_dim, d_pyr),
                nn.SiLU(),
                nn.Linear(d_pyr, 2 * self.hidden_dim),
            )
            nn.init.zeros_(self.film[-1].weight)
            nn.init.zeros_(self.film[-1].bias)

    def model_config(self) -> Dict[str, Any]:
        return {
            "act_config": self.act.model_config(),
            "use_tactile": self.use_tactile,
            "use_hierarchy": self.use_hierarchy,
            "d_pyr": self.d_pyr,
            "d_macro": self.d_macro,
            "lambda_film": self.lambda_film,
        }

    def _run_hierarchy_seq(
        self,
        z_vis_bar: torch.Tensor,      # (B, T, hidden_dim) detached
        state_seq: torch.Tensor,      # (B, T, state_dim)
        vis_valid_seq: torch.Tensor,  # (B, T, 1)
        occ_age_seq: torch.Tensor,    # (B, T, 1)
        tac_seq: Optional[torch.Tensor] = None,  # (B, T, 3, 12, 4)
        h_prev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[str, Any]:
        h1_p, h2_p, h3_p = h_prev if h_prev is not None else (None, None, None)
        c_wm = torch.cat([state_seq, z_vis_bar, vis_valid_seq, occ_age_seq], dim=-1)
        if self.use_tactile and self.touch_wm is not None:
            t_wm, g_wm = self.touch_wm(tac_seq, c_wm)
            stem_in = torch.cat([c_wm, t_wm], dim=-1)
        else:
            g_wm = torch.zeros(state_seq.shape[:2], device=state_seq.device)
            stem_in = c_wm

        h0 = self.wm_stem(stem_in)
        e1, h1_n = self.gru_l1(h0, h1_p)
        e1 = self.ln_l1(e1)

        s_est, h2_n = self.gru_l2(e1, h2_p)
        s_est = self.ln_l2(s_est)

        dz_occ = self.f_occ(s_est)
        z_hat_vis = vis_valid_seq * z_vis_bar + (1.0 - vis_valid_seq) * (z_vis_bar + dz_occ)

        phase_logits = self.f_phase(s_est)
        stage_logits = phase_logits[..., :4]
        hold_logit = phase_logits[..., 4:5]
        slip_logit = phase_logits[..., 5:6]
        phi_hat = torch.cat(
            [F.softmax(stage_logits, dim=-1), torch.sigmoid(hold_logit), torch.sigmoid(slip_logit)],
            dim=-1,
        )

        l3_in = self.l3_proj(
            torch.cat([s_est, state_seq, z_hat_vis.detach(), phi_hat], dim=-1)
        )
        s_task, h3_n = self.gru_l3(l3_in, h3_p)
        s_task = self.ln_l3(s_task)

        g_hat = self.f_subgoal(s_task)
        z_macro = self.f_macro(s_task)

        return {
            "e1": e1,
            "s_est": s_est,
            "z_hat_vis": z_hat_vis,
            "stage_logits": stage_logits,
            "hold_logit": hold_logit,
            "slip_logit": slip_logit,
            "phi_hat": phi_hat,
            "g_hat": g_hat,
            "z_macro": z_macro,
            "g_wm": g_wm,
            "h_next": (h1_n, h2_n, h3_n),
        }

    def _modulate_policy_context(
        self,
        z_live: torch.Tensor,         # (B, hidden_dim) WITH grad into ACT encoder
        state: torch.Tensor,          # (B, state_dim)
        vis_valid: torch.Tensor,      # (B, 1)
        occ_age: torch.Tensor,        # (B, 1)
        tac: Optional[torch.Tensor],  # (B, 3, 12, 4)
        hier_last: Optional[Dict[str, torch.Tensor]],
    ) -> Tuple[torch.Tensor, float]:
        if self.use_hierarchy and hier_last is not None:
            # Belief fallback under occlusion (stops grad into L2 belief)
            z_pi = vis_valid * z_live + (1.0 - vis_valid) * hier_last["z_hat_vis"].detach()
        else:
            z_pi = z_live

        g_val = 0.0
        if self.use_tactile and self.touch_pi is not None and tac is not None:
            c_pi = torch.cat([state, z_pi.detach(), vis_valid, occ_age], dim=-1)
            t_pi, g_pi = self.touch_pi(tac, c_pi)
            z_pi = z_pi + self.touch_pi_proj(t_pi)
            g_val = float(g_pi.mean().item())

        if self.use_hierarchy and hier_last is not None:
            # Bidirectional stop-gradient boundary + zero-init residual FiLM
            c_top = torch.cat(
                [hier_last["e1"], hier_last["phi_hat"], hier_last["g_hat"], hier_last["z_macro"]],
                dim=-1,
            ).detach()
            gb = self.film(c_top)
            gamma, beta = gb.chunk(2, dim=-1)
            z_mod = (1.0 + self.lambda_film * torch.tanh(gamma)) * z_pi + self.lambda_film * beta
            return z_mod, g_val
        return z_pi, g_val

    def forward_train(
        self,
        batch: Dict[str, Any],
        p_occ: float = 0.15,
        p_tac_drop: float = 0.10,
        loss_weights: Optional[Dict[str, float]] = None,
        action_groups: Sequence[Sequence[int]] = (),
        group_weights: Sequence[float] = (),
        kl_weight: float = 0.001,
        prior_l1_weight: float = 1.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        w = {
            "dyn": 0.25,
            "tac": 0.20,
            "occ": 0.80,
            "stage": 0.25,
            "hold": 0.15,
            "slip": 0.15,
            "sg": 0.35,
        }
        if loss_weights:
            w.update(loss_weights)

        state_seq = batch["state_seq"]          # (B, T, D_s)
        tac_seq = batch["tac_seq"]              # (B, T, 3, 12, 4)
        state_cur = state_seq[:, -1]            # (B, D_s)
        state_next = batch["state_next"]        # (B, D_s)
        state_subgoal = batch["state_subgoal"]  # (B, D_s)
        tac_next = batch["tac_next"]            # (B, 12, 4)
        act_cur = batch["action_cur"]           # (B, D_a)
        act_chunk = batch["actions"]            # (B, C, D_a)
        act_mask = batch["mask"]                # (B, C)
        stage_gt = batch["stage_id"]            # (B,)
        hold_gt = batch["holding"]              # (B, 1)
        slip_gt = batch["slip"]                 # (B, 1)
        images_cur = batch["images"]            # dict[cam -> (B, 3, H, W)]
        images_next = batch["images_next"]      # dict[cam -> (B, 3, H, W)]
        B, T, _ = state_seq.shape
        device = state_cur.device

        # Clean target visual latents (no gradients)
        with torch.no_grad():
            z_clean_cur = self.act.encode_observation(state_cur, images_cur).detach()
            z_clean_next = self.act.encode_observation(state_next, images_next).detach()

        # Synthetic visual blackout augmentation at rate p_occ
        vis_valid = torch.ones((B, 1), device=device)
        occ_age = torch.zeros((B, 1), device=device)
        images_in = images_cur
        if p_occ > 0.0 and self.training:
            occ_mask = (torch.rand((B,), device=device) < p_occ)
            if occ_mask.any():
                vis_valid[occ_mask] = 0.0
                occ_age[occ_mask] = torch.rand((int(occ_mask.sum().item()), 1), device=device) * 1.5
                # Freeze images using older frame (tm4) or zeroed noise on occluded samples
                images_in = {}
                for k, v in images_cur.items():
                    v_mod = v.clone()
                    # Replace with noisy/stale tensor on occluded items
                    v_mod[occ_mask] = 0.0
                    images_in[k] = v_mod

        # Whole-hand tactile dropout during training
        tac_seq_in = tac_seq
        if self.use_tactile and p_tac_drop > 0.0 and self.training:
            tdrop = (torch.rand((B, 1, 1, 1, 1), device=device) < p_tac_drop)
            tac_seq_in = tac_seq.masked_fill(tdrop, 0.0)

        # Live visual encoding (receives ONLY action-loss gradients on visible frames!)
        z_live_cur = self.act.encode_observation(state_cur, images_in)

        # Build sequence visual features for causal hierarchy (detached!)
        z_vis_bar_seq = z_live_cur.detach().unsqueeze(1).expand(B, T, self.hidden_dim)
        vv_seq = vis_valid.unsqueeze(1).expand(B, T, 1)
        oa_seq = occ_age.unsqueeze(1).expand(B, T, 1)

        hier_loss = torch.zeros((), device=device)
        twm_loss = torch.zeros((), device=device)
        metrics: Dict[str, float] = {}
        hier_last = None

        if self.use_hierarchy:
            h_out = self._run_hierarchy_seq(
                z_vis_bar_seq, state_seq, vv_seq, oa_seq, tac_seq=tac_seq_in
            )
            hier_last = {k: v[:, -1] for k, v in h_out.items() if torch.is_tensor(v) and v.ndim >= 2}

            # L1 TWM loss: predict single-step delta_state, delta_z_vis, and next-step 12-pad tactile
            twm_in = torch.cat(
                [hier_last["e1"], state_cur, hier_last["z_hat_vis"].detach(), act_cur], dim=-1
            )
            twm_pred = self.f_twm(twm_in)
            dp_hat = twm_pred[:, : self.state_dim]
            dz_hat = twm_pred[:, self.state_dim : self.state_dim + self.hidden_dim]
            l_dyn = F.smooth_l1_loss(dp_hat, state_next - state_cur) + F.smooth_l1_loss(
                dz_hat, z_clean_next - z_clean_cur
            )
            l_tac = torch.zeros((), device=device)
            if self.use_tactile:
                tac_logits = twm_pred[:, self.state_dim + self.hidden_dim :].reshape(B, 12, 4)
                c_gt = (tac_next[..., 0] > 0.5).float()
                l_bce = F.binary_cross_entropy_with_logits(tac_logits[..., 0], c_gt)
                f_pred = torch.sigmoid(tac_logits[..., 1:])
                f_err = F.smooth_l1_loss(f_pred, tac_next[..., 1:], reduction="none").mean(dim=-1)
                l_force = (c_gt * f_err).sum() / c_gt.sum().clamp_min(1.0)
                l_tac = l_bce + l_force
            twm_loss = w["dyn"] * l_dyn + w["tac"] * l_tac

            # L2 occlusion belief loss (active on occluded samples)
            occ_sel = (vis_valid[:, 0] < 0.5)
            if occ_sel.any():
                l_occ = F.smooth_l1_loss(hier_last["z_hat_vis"][occ_sel], z_clean_cur[occ_sel])
            else:
                l_occ = torch.zeros((), device=device)

            # L2 stage / hold / slip losses
            l_stage = F.cross_entropy(hier_last["stage_logits"], stage_gt)
            l_hold = F.binary_cross_entropy_with_logits(hier_last["hold_logit"], hold_gt)
            l_slip = F.binary_cross_entropy_with_logits(
                hier_last["slip_logit"], slip_gt, pos_weight=torch.tensor(5.0, device=device)
            )

            # L3 subgoal loss
            l_sg = F.smooth_l1_loss(hier_last["g_hat"], state_subgoal)

            hier_loss = (
                w["occ"] * l_occ
                + w["stage"] * l_stage
                + w["hold"] * l_hold
                + w["slip"] * l_slip
                + w["sg"] * l_sg
            )
            metrics["l_twm"] = float(twm_loss.item())
            metrics["l_occ"] = float(l_occ.item())
            metrics["l_stage"] = float(l_stage.item())
            metrics["st_acc"] = float((hier_last["stage_logits"].argmax(dim=-1) == stage_gt).float().mean().item())

        # Policy branch (ACT CVAE + FiLM + Gated Touch)
        z_mod, g_pi = self._modulate_policy_context(
            z_live_cur, state_cur, vis_valid, occ_age, tac_seq_in[:, -1], hier_last
        )
        zero_latent = torch.zeros((B, self.act.latent_dim), dtype=z_mod.dtype, device=device)
        prior_pred = self.act.decode(z_mod, zero_latent)
        mu, logvar = self.act.encode_posterior(z_mod, act_chunk, act_mask)
        latent = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        post_pred = self.act.decode(z_mod, latent)

        l_post = TA.masked_l1(post_pred, act_chunk, act_mask, action_groups, group_weights)
        l_prior = TA.masked_l1(prior_pred, act_chunk, act_mask, action_groups, group_weights)
        l_kl = TA.kl_div(mu, logvar)
        l_act = l_post + prior_l1_weight * l_prior + kl_weight * l_kl

        total = l_act + twm_loss + hier_loss
        metrics["l_act"] = float(l_act.item())
        metrics["l_prior"] = float(l_prior.item())
        metrics["gate"] = g_pi
        return total, metrics

    @torch.no_grad()
    def act_chunk_step(
        self,
        state: torch.Tensor,          # (1, D_s)
        images: Mapping[str, torch.Tensor],
        vis_valid: float,
        occ_age: float,
        tac: Optional[torch.Tensor],  # (1, 3, 12, 4)
        h_prev: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, float, Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
        device = state.device
        vv = torch.tensor([[float(vis_valid)]], dtype=torch.float32, device=device)
        oa = torch.tensor([[float(occ_age)]], dtype=torch.float32, device=device)
        imgs_in = {k: torch.zeros_like(v) for k, v in images.items()} if vis_valid < 0.5 else images
        z_live = self.act.encode_observation(state, imgs_in)

        hier_last = None
        h_next = h_prev
        if self.use_hierarchy:
            tac_seq = tac.unsqueeze(1) if tac is not None else None
            h_out = self._run_hierarchy_seq(
                z_live.detach().unsqueeze(1),
                state.unsqueeze(1),
                vv.unsqueeze(1),
                oa.unsqueeze(1),
                tac_seq=tac_seq,
                h_prev=h_prev,
            )
            hier_last = {k: v[:, -1] for k, v in h_out.items() if torch.is_tensor(v) and v.ndim >= 2}
            h_next = h_out["h_next"]

        z_mod, g_pi = self._modulate_policy_context(z_live, state, vv, oa, tac, hier_last)
        zero_latent = torch.zeros((state.shape[0], self.act.latent_dim), dtype=z_mod.dtype, device=device)
        chunk = self.act.decode(z_mod, zero_latent)
        return chunk, g_pi, h_next


# ---------------------------------------------------------------------------
# 2. Sequence-Aware Official ACT + Tactile Dataset
# ---------------------------------------------------------------------------

class DexTacACTDataset(Dataset):
    """Wraps DexArena's official act_multicamera_numpy_v1 layout with calibrated tactile & sequence history."""

    def __init__(
        self,
        info,
        episodes,
        stats,
        chunk_size: int = 25,
        seq_len: int = 8,
        image_mean: Sequence[float] = (0.485, 0.456, 0.406),
        image_std: Sequence[float] = (0.229, 0.224, 0.225),
        min_chunk_valid_steps: int = 5,
    ):
        self.info = info
        self.episodes = list(episodes)
        self.stats = stats
        self.chunk_size = int(chunk_size)
        self.seq_len = int(seq_len)
        self.min_chunk_valid_steps = int(min_chunk_valid_steps)
        self.image_mean = torch.tensor(image_mean, dtype=torch.float32).view(3, 1, 1)
        self.image_std = torch.tensor(image_std, dtype=torch.float32).view(3, 1, 1)

        self.index: List[Tuple[int, int, int]] = []  # (ep_start, frame, ep_end)
        for ep in self.episodes:
            minimum = min(self.min_chunk_valid_steps, ep.end - ep.start)
            last_start = ep.end - minimum
            for f in range(ep.start, last_start + 1):
                self.index.append((ep.start, f, ep.end))

        self.state = None
        self.action = None
        self.images = None
        self.tactile = None
        self.stage_id = None
        self.holding = None
        self.slip = None
        self._open()

    def _open(self) -> None:
        if self.state is None:
            self.state = np.load(self.info.root / "state.npy", mmap_mode="r")
            self.action = np.load(self.info.root / "action.npy", mmap_mode="r")
            self.images = {
                cam.name: np.load(self.info.root / cam.file, mmap_mode="r")
                for cam in self.info.cameras
            }
            self.tactile = np.load(self.info.root / "tactile.npy", mmap_mode="r")
            self.stage_id = np.load(self.info.root / "stage_id.npy", mmap_mode="r")
            self.holding = np.load(self.info.root / "holding.npy", mmap_mode="r")
            self.slip = np.load(self.info.root / "slip.npy", mmap_mode="r")

    def __getstate__(self):
        d = self.__dict__.copy()
        for k in ("state", "action", "images", "tactile", "stage_id", "holding", "slip"):
            d[k] = None
        return d

    def __len__(self) -> int:
        return len(self.index)

    def _norm_state(self, s: np.ndarray) -> np.ndarray:
        s = s[..., np.asarray(self.info.state_indices, dtype=np.int64)].astype(np.float32)
        return (s - self.stats.obs_mean) / self.stats.obs_std

    def _load_imgs(self, frame: int) -> Dict[str, torch.Tensor]:
        out = {}
        for cam in self.info.cameras:
            arr = np.array(self.images[cam.name][frame], dtype=np.uint8, copy=True)
            t = torch.from_numpy(arr).permute(2, 0, 1).float().div_(255.0)
            out[cam.name] = (t - self.image_mean) / self.image_std
        return out

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        self._open()
        ep_start, frame, ep_end = self.index[idx]

        # Causal history indices [frame - seq_len + 1 .. frame], clamped at ep_start
        seq_idx = [max(ep_start, frame - self.seq_len + 1 + i) for i in range(self.seq_len)]
        state_seq = self._norm_state(np.array(self.state[seq_idx], copy=True))
        tac_seq = np.array(self.tactile[seq_idx], dtype=np.float32, copy=True)

        next_f = min(ep_end - 1, frame + 1)
        state_next = self._norm_state(np.array(self.state[next_f], copy=True))
        tac_next = np.array(self.tactile[next_f, -1], dtype=np.float32, copy=True)  # (12, 4)

        # Subgoal target: next stage transition clamped in [frame+8, frame+25]
        cur_stage = int(self.stage_id[frame])
        sg_f = min(ep_end - 1, frame + 25)
        for j in range(min(ep_end - 1, frame + 8), min(ep_end, frame + 26)):
            if int(self.stage_id[j]) != cur_stage:
                sg_f = j
                break
        state_subgoal = self._norm_state(np.array(self.state[sg_f], copy=True))

        # Action chunk (exact official ACT padding & normalization)
        end = min(frame + self.chunk_size, ep_end)
        acts = np.array(self.action[frame:end], dtype=np.float32, copy=True)
        valid = len(acts)
        if valid < self.chunk_size:
            acts = np.concatenate([acts, np.repeat(acts[-1:], self.chunk_size - valid, axis=0)], axis=0)
        acts_norm = (acts - self.stats.action_mean) / self.stats.action_std
        mask = np.zeros(self.chunk_size, dtype=np.float32)
        mask[:valid] = 1.0

        return {
            "state_seq": torch.from_numpy(state_seq),
            "tac_seq": torch.from_numpy(tac_seq),
            "state_next": torch.from_numpy(state_next),
            "state_subgoal": torch.from_numpy(state_subgoal),
            "tac_next": torch.from_numpy(tac_next),
            "action_cur": torch.from_numpy(acts_norm[0]),
            "actions": torch.from_numpy(acts_norm),
            "mask": torch.from_numpy(mask),
            "stage_id": torch.tensor(cur_stage, dtype=torch.long),
            "holding": torch.tensor([float(self.holding[frame])], dtype=torch.float32),
            "slip": torch.tensor([float(self.slip[frame])], dtype=torch.float32),
            "images": self._load_imgs(frame),
            "images_next": self._load_imgs(next_f),
        }


def save_dextac_act_ckpt(
    path: Path,
    model: DexTacMimicACTPolicy,
    stats,
    step: int,
    args_dict: Dict[str, Any],
    split: Dict[str, Any],
) -> None:
    tmp = path.with_suffix(".tmp")
    torch.save(
        {
            "format": "dextac_act_v1",
            "step": int(step),
            "model_config": model.model_config(),
            "model_state_dict": model.state_dict(),
            "stats": stats.to_dict(),
            "args": args_dict,
            "split": split,
        },
        tmp,
    )
    tmp.replace(path)
    print(f"[SAVE] {path}", flush=True)


def load_dextac_act_ckpt(path: str, device: torch.device):
    ck = torch.load(path, map_location=device, weights_only=False)
    mcfg = dict(ck["model_config"])
    mcfg["act_config"] = dict(mcfg["act_config"])
    mcfg["act_config"]["image_encoder_pretrained"] = False
    model = DexTacMimicACTPolicy(**mcfg).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    stats = TA.Stats.from_dict(ck["stats"])
    return model, stats, ck


def _to_device(batch: Dict[str, Any], device: torch.device) -> Dict[str, Any]:
    out = {}
    for k, v in batch.items():
        if isinstance(v, dict):
            out[k] = {ik: iv.to(device, non_blocking=True) for ik, iv in v.items()}
        elif torch.is_tensor(v):
            out[k] = v.to(device, non_blocking=True)
        else:
            out[k] = v
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--arm", choices=["dextac_act", "dextac_act_v", "act_occaug"], default="dextac_act")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--chunk_size", type=int, default=25)
    ap.add_argument("--seq_len", type=int, default=8)
    ap.add_argument("--p_occ", type=float, default=0.15)
    ap.add_argument("--p_tac_drop", type=float, default=0.10)
    ap.add_argument("--validation_ratio", type=float, default=0.1)
    ap.add_argument("--save_every", type=int, default=4000)
    ap.add_argument("--log_every", type=int, default=500)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--init_from_official_act", default="")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    info = TA.load_dataset_info(args.dataset_dir, (), "all", 0, 0)
    episodes = TA.load_episodes(info, filter_success=True, include_ids=(), exclude_ids=())
    train_eps, val_eps = TA.split_episodes(episodes, args.validation_ratio, args.seed)
    split = {"train": [e.episode_id for e in train_eps], "validation": [e.episode_id for e in val_eps]}
    (out_dir / "split.json").write_text(json.dumps(split, indent=2))

    # Official ACT normalization stats
    stats = TA.compute_stats(info, train_eps, state_std_floor=0.001, action_std_floor=0.01)

    train_ds = DexTacACTDataset(info, train_eps, stats, chunk_size=args.chunk_size, seq_len=args.seq_len)
    val_ds = DexTacACTDataset(info, val_eps, stats, chunk_size=args.chunk_size, seq_len=args.seq_len) if val_eps else None

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=2, pin_memory=True)
        if val_ds is not None else None
    )

    act_cfg = {
        "state_dim": info.state_dim,
        "action_dim": info.action_dim,
        "camera_names": [c.name for c in info.cameras],
        "image_sizes": {c.name: [c.height, c.width] for c in info.cameras},
        "chunk_size": args.chunk_size,
        "hidden_dim": 256,
        "latent_dim": 32,
        "nheads": 4,
        "num_encoder_layers": 2,
        "num_decoder_layers": 4,
        "fusion_layers": 2,
        "dropout": 0.1,
        "image_encoder_backbone": "resnet18",
        "image_encoder_pretrained": True,
        "image_encoder_channels": [32, 64, 128, 256],
    }
    use_tac = args.arm == "dextac_act"
    use_hier = args.arm in ("dextac_act", "dextac_act_v")

    model = DexTacMimicACTPolicy(
        act_cfg, use_tactile=use_tac, use_hierarchy=use_hier, d_pyr=256, d_macro=64, lambda_film=0.25
    ).to(device)

    if args.init_from_official_act:
        ock = torch.load(args.init_from_official_act, map_location=device, weights_only=False)
        model.act.load_state_dict(ock["model_state_dict"])
        print(f"[INIT] Warm-started ACT backbone from {args.init_from_official_act}", flush=True)

    # Official DexArena arm/hand action loss group weights
    if info.action_dim == 29:
        action_groups = [list(range(0, 7)), list(range(7, 29))]
        group_weights = [2.0, 1.0]
    elif info.action_dim == 58:
        action_groups = [list(range(0, 7)) + list(range(29, 36)), list(range(7, 29)) + list(range(36, 58))]
        group_weights = [2.0, 1.0]
    else:
        action_groups, group_weights = (), ()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[DEXTAC-ACT] arm={args.arm} dir={args.dataset_dir} train_eps={len(train_eps)} val_eps={len(val_eps)} "
        f"state={info.state_dim} act={info.action_dim} cams={len(info.cameras)} steps={args.steps} "
        f"p_occ={args.p_occ} params={n_params:,}",
        flush=True,
    )

    t0 = time.time()
    step = 0
    history = []
    it = iter(train_loader)
    model.train()

    while step < args.steps:
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        batch = _to_device(batch, device)

        optimizer.zero_grad(set_to_none=True)
        loss, m = model.forward_train(
            batch, p_occ=args.p_occ, p_tac_drop=args.p_tac_drop,
            action_groups=action_groups, group_weights=group_weights,
            kl_weight=0.001, prior_l1_weight=1.0,
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()
        step += 1

        if step % args.log_every == 0 or step == args.steps:
            val_prior = -1.0
            if val_loader is not None and (step % args.save_every == 0 or step == args.steps):
                model.eval()
                v_vals = []
                with torch.no_grad():
                    for vi, vb in enumerate(val_loader):
                        if vi >= 20:
                            break
                        vb = _to_device(vb, device)
                        _, vm = model.forward_train(
                            vb, p_occ=0.0, p_tac_drop=0.0,
                            action_groups=action_groups, group_weights=group_weights,
                        )
                        v_vals.append(vm["l_prior"])
                val_prior = float(np.mean(v_vals)) if v_vals else -1.0
                model.train()
            rec = {"step": step, "t": round(time.time() - t0, 1), **m, "val_prior": val_prior}
            history.append(rec)
            print(
                f"  step {step:5d}/{args.steps} | act={m['l_act']:.4f} prior={m['l_prior']:.4f} "
                f"twm={m.get('l_twm',0):.4f} occ={m.get('l_occ',0):.4f} st_acc={m.get('st_acc',0):.3f} "
                f"gate={m['gate']:.3f} va={val_prior:.4f} t={time.time()-t0:.0f}s",
                flush=True,
            )

        if step % args.save_every == 0 or step == args.steps:
            save_dextac_act_ckpt(
                out_dir / f"ckpt_{step:05d}.pt", model, stats, step, vars(args), split
            )

    (out_dir / "train_metrics.json").write_text(json.dumps({"args": vars(args), "history": history}, indent=2))
    print(f"[DEXTAC-ACT DONE] {out_dir} elapsed={time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
