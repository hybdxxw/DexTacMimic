"""Official-route RGB Visuo-Tactile Models (ZERO privileged object state at inference!).

All 4 arms share the EXACT SAME MultiViewResNet18Encoder (ResNet18Conv(GN)+SpatialSoftmax(32kp->64D/view)
+ CropRandomizer(84->76)):
  - rgb_bc_rnn               : Official DexMimicGen deterministic BC-RNN anchor (2-layer 1000-D LSTM)
  - rgb_flat_flow_vision     : Flat WindowEncoder + FlowActionHead (no pyramid, no tactile)
  - rgb_pyramid_vision       : Full-Resolution Multi-Dilation Pyramid (W=8, d=1/2/3, detach firewall), tac=0
  - rgb_pyramid_visuotactile : Full Pyramid + 12-pad context-gated tactile + latent/tactile L2 DWM
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from rgb_backbone import MultiViewResNet18Encoder
from common import (
    CHANNELS,
    NUM_STAGES,
    PADS,
    TOUCH_EMBED_DIM,
    FixedNormalizer,
    FlowActionHead,
    ResBlock,
    WindowEncoder,
    tactile_supervision_loss,
)
from common import GatedBimanualTouchEncoder
from common import DilatedConvRes1D, OrderedTemporalReadout


class RGBBCRNNModel(nn.Module):
    """Official DexMimicGen deterministic BC-RNN baseline (no GMM, matching paper finding)."""

    def __init__(
        self,
        num_views: int,
        prop_dim: int,
        act_dim: int,
        hidden: int = 1000,
        crop_size: int = 76,
    ):
        super().__init__()
        self.arm_name = "rgb_bc_rnn"
        self.is_rnn = True
        self.use_tactile = False
        self.num_views = num_views
        self.prop_dim = prop_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.win_len = 1
        self.chunk_len = 1

        self.prop_norm = FixedNormalizer(prop_dim)
        self.act_norm = FixedNormalizer(act_dim)
        self.vis_enc = MultiViewResNet18Encoder(num_views=num_views, out_dim_per_view=64, crop_size=crop_size)
        in_dim = self.vis_enc.out_dim + prop_dim
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, act_dim)

    def forward(self, imgs_seq: torch.Tensor, prop_seq: torch.Tensor, h_prev=None):
        z_vis = self.vis_enc(imgs_seq)  # (B, T, V*64)
        p_n = self.prop_norm.encode(prop_seq)
        x = torch.cat([z_vis, p_n], dim=-1)
        out, h_next = self.lstm(x, h_prev)
        return self.head(out), h_next

    @torch.no_grad()
    def step(self, img_t: torch.Tensor, prop_t: torch.Tensor, h_prev=None):
        # img_t: (1, 1, V, H, W, 3), prop_t: (1, 1, prop_dim)
        pred_n, h_next = self.forward(img_t, prop_t, h_prev=h_prev)
        act = self.act_norm.decode(pred_n[:, -1, :])
        return act, h_next


class RGBFlatFlowModel(nn.Module):
    """Flat WindowEncoder + FlowActionHead using the exact same RGB backbone (no pyramid, no tactile)."""

    def __init__(
        self,
        num_views: int,
        prop_dim: int,
        act_dim: int,
        win_len: int = 8,
        chunk_len: int = 16,
        crop_size: int = 76,
    ):
        super().__init__()
        self.arm_name = "rgb_flat_flow_vision"
        self.is_rnn = False
        self.is_pyramid = False
        self.use_tactile = False
        self.num_views = num_views
        self.prop_dim = prop_dim
        self.act_dim = act_dim
        self.win_len = win_len
        self.chunk_len = chunk_len

        self.prop_norm = FixedNormalizer(prop_dim)
        self.act_norm = FixedNormalizer(act_dim)
        self.vis_enc = MultiViewResNet18Encoder(num_views=num_views, out_dim_per_view=64, crop_size=crop_size)
        self.vis_dim = self.vis_enc.out_dim
        self.encoder = WindowEncoder(step_dim=prop_dim + self.vis_dim, win_len=win_len, out_dim=256)
        self.flow = FlowActionHead(cond_dim=256, chunk_len=chunk_len, act_dim=act_dim, hidden=384, n_blocks=3)

    def encode(self, imgs_w: torch.Tensor, prop_w: torch.Tensor) -> torch.Tensor:
        z_vis = self.vis_enc(imgs_w)
        p_n = self.prop_norm.encode(prop_w)
        return self.encoder(torch.cat([p_n, z_vis], dim=-1))

    @torch.no_grad()
    def predict_chunk(
        self,
        imgs_w: torch.Tensor,
        prop_w: torch.Tensor,
        vis_valid_w: torch.Tensor,
        occ_age_w: torch.Tensor,
        tac_w: torch.Tensor,
        n_steps: int = 10,
        n_dwm_candidates: int = 1,
    ) -> Dict[str, torch.Tensor]:
        cond = self.encode(imgs_w, prop_w)
        chunk_n = self.flow.sample(cond, n_steps=n_steps, deterministic=True)
        return {
            "action_chunk": self.act_norm.decode(chunk_n),
            "stage_logits": torch.zeros((imgs_w.shape[0], NUM_STAGES), device=imgs_w.device),
            "p_slip": torch.zeros((imgs_w.shape[0], 1), device=imgs_w.device),
            "touch_gate_mean": torch.zeros((), device=imgs_w.device),
        }


class RGBPyramidVisuoTacModel(nn.Module):
    """Official-route RGB Full-Resolution Multi-Dilation Pyramid with Gradient Firewall."""

    def __init__(
        self,
        num_views: int,
        prop_dim: int,
        eef_dim: int,
        act_dim: int,
        use_tactile: bool = True,
        win_len: int = 8,
        chunk_len: int = 16,
        macro_latent_dim: int = 64,
        crop_size: int = 76,
    ):
        super().__init__()
        self.arm_name = "rgb_pyramid_visuotactile" if use_tactile else "rgb_pyramid_vision"
        self.is_rnn = False
        self.is_pyramid = True
        self.use_tactile = use_tactile
        self.num_views = num_views
        self.prop_dim = prop_dim
        self.eef_dim = eef_dim
        self.act_dim = act_dim
        self.win_len = win_len
        self.chunk_len = chunk_len
        self.macro_latent_dim = macro_latent_dim

        self.prop_norm = FixedNormalizer(prop_dim)
        self.eef_norm = FixedNormalizer(eef_dim)
        self.act_norm = FixedNormalizer(act_dim)

        self.vis_enc = MultiViewResNet18Encoder(num_views=num_views, out_dim_per_view=64, crop_size=crop_size)
        self.vis_dim = self.vis_enc.out_dim
        self.subgoal_dim = eef_dim + self.vis_dim

        c_pyr = 128
        ctx_dim = prop_dim + self.vis_dim + 2  # [prop_n, z_vis, vis_valid, occ_age]

        # ---- PART A: Full-Resolution Multi-Dilation Pyramid (latent visual + physics) ----
        self.touch_pyr = GatedBimanualTouchEncoder(ctx_dim=ctx_dim, enabled=use_tactile)
        self.pyr_stem = nn.Sequential(
            nn.Linear(ctx_dim + TOUCH_EMBED_DIM, c_pyr),
            nn.LayerNorm(c_pyr),
            nn.SiLU(),
        )
        # Level L2 (d=1, RF=3): Latent Contact Physics Core (DWM)
        self.pyr_l2 = DilatedConvRes1D(c_pyr, dilation=1, dropout=0.05)
        dwm_in = c_pyr + prop_dim + self.vis_dim + act_dim
        dwm_out = prop_dim + self.vis_dim + (PADS * CHANNELS if use_tactile else 0)
        self.head_l2_dwm = nn.Sequential(
            nn.Linear(dwm_in, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Linear(224, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            nn.Linear(224, dwm_out),
        )
        nn.init.zeros_(self.head_l2_dwm[-1].weight)
        nn.init.zeros_(self.head_l2_dwm[-1].bias)

        # Level L3 (d=2, RF=5): Latent Occlusion Belief Filter & Phase/Stage Gate
        self.pyr_l3 = DilatedConvRes1D(c_pyr, dilation=2, dropout=0.05)
        self.l3_readout = OrderedTemporalReadout(c_pyr, compress_ch=80, win_len=win_len, out_dim=224)
        self.head_l3_occ_delta = nn.Sequential(
            nn.Linear(224, 160),
            nn.LayerNorm(160),
            nn.SiLU(),
            nn.Linear(160, self.vis_dim),
        )
        nn.init.zeros_(self.head_l3_occ_delta[-1].weight)
        nn.init.zeros_(self.head_l3_occ_delta[-1].bias)
        self.head_l3_phase = nn.Sequential(
            nn.Linear(224, 128),
            nn.SiLU(),
            nn.Linear(128, NUM_STAGES + 2),
        )

        # Level L4 Apex (d=3, RF=7): Non-privileged Macro Subgoal [eef14, z_vis_future]
        self.pyr_l4 = DilatedConvRes1D(c_pyr, dilation=3, dropout=0.05)
        l4_in = c_pyr + prop_dim + self.vis_dim + NUM_STAGES + 2
        self.l4_net = nn.Sequential(
            nn.Linear(l4_in, 224),
            nn.LayerNorm(224),
            nn.SiLU(),
            ResBlock(224, dropout=0.05),
        )
        self.head_l4_subgoal = nn.Linear(224, self.subgoal_dim)
        self.head_l4_z = nn.Sequential(
            nn.Linear(224, macro_latent_dim),
            nn.LayerNorm(macro_latent_dim),
            nn.SiLU(),
        )

        # ---- PART B: L1 Full-Resolution Execution Base (Gradient-Firewalled!) ----
        self.touch_exec = GatedBimanualTouchEncoder(ctx_dim=ctx_dim, enabled=use_tactile)
        self.exec_stem = nn.Sequential(
            nn.Linear(prop_dim + self.vis_dim + TOUCH_EMBED_DIM, c_pyr),
            nn.LayerNorm(c_pyr),
            nn.SiLU(),
        )
        top_down_film_dim = c_pyr + macro_latent_dim + NUM_STAGES + 2
        self.exec_l1 = DilatedConvRes1D(c_pyr, dilation=1, cond_dim=top_down_film_dim, dropout=0.05)
        self.exec_readout = OrderedTemporalReadout(c_pyr, compress_ch=80, win_len=win_len, out_dim=256)

        flow_cond_dim = 256 + self.subgoal_dim + macro_latent_dim + NUM_STAGES + 2
        self.flow = FlowActionHead(cond_dim=flow_cond_dim, chunk_len=chunk_len, act_dim=act_dim, hidden=384, n_blocks=3)

    def encode_pyramid(
        self,
        imgs_w: torch.Tensor,      # (B, W, V, H, W, 3)
        prop_w: torch.Tensor,      # (B, W, prop_dim)
        vis_valid_w: torch.Tensor, # (B, W, 1)
        occ_age_w: torch.Tensor,   # (B, W, 1)
        tac_w: torch.Tensor,       # (B, W, 3, 12, 4)
        z_vis_override: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        z_vis = self.vis_enc(imgs_w) if z_vis_override is None else z_vis_override  # (B, W, vis_dim)
        prop_n = self.prop_norm.encode(prop_w)
        ctx = torch.cat([prop_n, z_vis, vis_valid_w, occ_age_w], dim=-1)

        # Part A: Multi-Dilation Pyramid
        t_pyr, gate_pyr = self.touch_pyr(tac_w, ctx)
        h0 = self.pyr_stem(torch.cat([ctx, t_pyr], dim=-1)).transpose(1, 2)  # (B, 128, W)
        e2 = self.pyr_l2(h0)
        e3 = self.pyr_l3(e2)
        e4 = self.pyr_l4(e3)

        # L3: Latent Occlusion Belief Filter + Stage/Hold/Slip
        l3_feat = self.l3_readout(e3)
        vv_last = vis_valid_w[:, -1]
        dv_occ = self.head_l3_occ_delta(l3_feat)
        z_vis_hat = vv_last * z_vis[:, -1] + (1.0 - vv_last) * (z_vis[:, -1] + dv_occ)

        ph = self.head_l3_phase(l3_feat)
        stage_logits = ph[:, :NUM_STAGES]
        hold_logits = ph[:, NUM_STAGES : NUM_STAGES + 1]
        slip_logits = ph[:, NUM_STAGES + 1 : NUM_STAGES + 2]
        p_stage = F.softmax(stage_logits, dim=-1)
        p_hold = torch.sigmoid(hold_logits)
        p_slip = torch.sigmoid(slip_logits)

        # L4 Apex: Non-privileged Macro Subgoal [eef14_n, z_vis_future]
        l4_in = torch.cat([e4[:, :, -1], prop_n[:, -1], z_vis_hat.detach(), p_stage, p_hold, p_slip], dim=-1)
        l4_feat = self.l4_net(l4_in)
        subgoal_hat = self.head_l4_subgoal(l4_feat)
        z_macro = self.head_l4_z(l4_feat)

        # GRADIENT FIREWALL: Part A outputs strictly .detach()ed before Part B!
        # Live z_vis still flows to vis_enc from L1 Flow (and from Part A under full loss).
        z_vis_hat_det = z_vis_hat.detach()
        sg_det = subgoal_hat.detach()
        zm_det = z_macro.detach()
        ps_det = p_stage.detach()
        ph_det = p_hold.detach()
        pl_det = p_slip.detach()
        e2_det = e2[:, :, -1].detach()

        # Replace last frame with filtered latent ONLY when occluded (preserves live gradient when visible)
        z_last_l1 = vv_last * z_vis[:, -1] + (1.0 - vv_last) * z_vis_hat_det
        z_vis_for_l1 = torch.cat([z_vis[:, :-1], z_last_l1.unsqueeze(1)], dim=1)

        t_exec, gate_exec = self.touch_exec(tac_w, ctx)
        x_l1 = self.exec_stem(torch.cat([prop_n, z_vis_for_l1, t_exec], dim=-1)).transpose(1, 2)
        film_cond = torch.cat([e2_det, zm_det, ps_det, ph_det, pl_det], dim=-1)
        p1_seq = self.exec_l1(x_l1, cond=film_cond)
        l1_feat = self.exec_readout(p1_seq)

        cond = torch.cat([l1_feat, sg_det, zm_det, ps_det, ph_det, pl_det], dim=-1)
        return {
            "cond": cond,
            "p2": e2[:, :, -1],
            "prop_n_last": prop_n[:, -1],
            "z_vis_last": z_vis[:, -1],
            "z_vis_hat": z_vis_hat,
            "stage_logits": stage_logits,
            "p_stage": p_stage,
            "subgoal_hat": subgoal_hat,
            "hold_logits": hold_logits,
            "slip_logits": slip_logits,
            "p_hold": p_hold,
            "p_slip": p_slip,
            "touch_gate_mean": 0.5 * (gate_pyr.mean() + gate_exec.mean()),
        }

    def predict_dwm_from_l2(
        self,
        p2: torch.Tensor,
        prop_n: torch.Tensor,
        z_vis_hat: torch.Tensor,
        act0_n: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        y = self.head_l2_dwm(torch.cat([p2, prop_n, z_vis_hat, act0_n], dim=-1))
        d_prop = y[..., : self.prop_dim]
        d_zvis = y[..., self.prop_dim : self.prop_dim + self.vis_dim]
        if not self.use_tactile:
            return d_prop, d_zvis, None
        tac_logits = y[..., self.prop_dim + self.vis_dim :].reshape(*y.shape[:-1], PADS, CHANNELS)
        return d_prop, d_zvis, tac_logits

    @torch.no_grad()
    def predict_chunk(
        self,
        imgs_w: torch.Tensor,
        prop_w: torch.Tensor,
        vis_valid_w: torch.Tensor,
        occ_age_w: torch.Tensor,
        tac_w: torch.Tensor,
        n_steps: int = 10,
        n_dwm_candidates: int = 4,
    ) -> Dict[str, torch.Tensor]:
        enc = self.encode_pyramid(imgs_w, prop_w, vis_valid_w, occ_age_w, tac_w)
        if n_dwm_candidates <= 1:
            chunk_n = self.flow.sample(enc["cond"], n_steps=n_steps, deterministic=True)
            enc["action_chunk"] = self.act_norm.decode(chunk_n)
            return enc

        b = imgs_w.shape[0]
        k = n_dwm_candidates
        cond_k = enc["cond"].repeat_interleave(k, dim=0)
        a_init = torch.randn(b, k, self.chunk_len, self.act_dim, device=imgs_w.device, dtype=enc["cond"].dtype) * 0.35
        a_init[:, 0].zero_()
        a_cur = a_init.reshape(b * k, self.chunk_len, self.act_dim)
        dt = 1.0 / n_steps
        for i in range(n_steps):
            t_val = torch.full((b * k,), (i + 0.5) * dt, device=imgs_w.device, dtype=enc["cond"].dtype)
            a_cur = a_cur + dt * self.flow.velocity(a_cur, t_val, cond_k)
        chunks_k = a_cur

        p2_k = enc["p2"].repeat_interleave(k, dim=0)
        prop_k = enc["prop_n_last"].repeat_interleave(k, dim=0)
        zvis_k = enc["z_vis_hat"].repeat_interleave(k, dim=0)
        _, d_zvis, _ = self.predict_dwm_from_l2(p2_k, prop_k, zvis_k, chunks_k[:, 0, :])
        zvis_pred_next = zvis_k + d_zvis

        sg_zvis = enc["subgoal_hat"][:, self.eef_dim :].repeat_interleave(k, dim=0)
        goal_dist = ((zvis_pred_next - sg_zvis) ** 2).mean(dim=-1)
        jerk = ((chunks_k[:, 1, :] - chunks_k[:, 0, :]) ** 2).mean(dim=-1)
        score = -goal_dist - 0.05 * jerk

        best_idx = score.reshape(b, k).argmax(dim=-1)
        chunks_bk = chunks_k.reshape(b, k, self.chunk_len, self.act_dim)
        best_chunk_n = chunks_bk[torch.arange(b, device=imgs_w.device), best_idx]
        enc["action_chunk"] = self.act_norm.decode(best_chunk_n)
        return enc


class RGBBCRNNVisuoTacModel(nn.Module):
    """Official DexMimicGen BC-RNN + context-gated 12-pad bimanual tactile encoder."""

    def __init__(
        self,
        num_views: int,
        prop_dim: int,
        act_dim: int,
        hidden: int = 1000,
        crop_size: int = 76,
    ):
        super().__init__()
        self.arm_name = "rgb_bc_rnn_vt"
        self.is_rnn = True
        self.is_pyramid_rnn = False
        self.use_tactile = True
        self.num_views = num_views
        self.prop_dim = prop_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.win_len = 1
        self.chunk_len = 1

        self.prop_norm = FixedNormalizer(prop_dim)
        self.act_norm = FixedNormalizer(act_dim)
        self.vis_enc = MultiViewResNet18Encoder(num_views=num_views, out_dim_per_view=64, crop_size=crop_size)
        self.vis_dim = self.vis_enc.out_dim
        self.touch_exec = GatedBimanualTouchEncoder(ctx_dim=prop_dim + self.vis_dim + 2, enabled=True)
        in_dim = self.vis_dim + prop_dim + TOUCH_EMBED_DIM
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=2, batch_first=True)
        self.head = nn.Linear(hidden, act_dim)

    def forward_seq(
        self,
        imgs_seq: torch.Tensor,
        prop_seq: torch.Tensor,
        vis_valid_seq: torch.Tensor,
        occ_age_seq: torch.Tensor,
        tac_seq: torch.Tensor,
        h_prev=None,
    ):
        z_vis = self.vis_enc(imgs_seq)
        p_n = self.prop_norm.encode(prop_seq)
        ctx = torch.cat([p_n, z_vis.detach(), vis_valid_seq, occ_age_seq], dim=-1)
        t_exec, gate_exec = self.touch_exec(tac_seq, ctx)
        t_exec = F.dropout(t_exec, p=0.15, training=self.training)
        out, h_next = self.lstm(torch.cat([z_vis, p_n, t_exec], dim=-1), h_prev)
        return {
            "pred_n": self.head(out),
            "touch_gate_mean": gate_exec.mean(),
            "touch_gate_seq": gate_exec,
        }, h_next

    @torch.no_grad()
    def step(
        self,
        img_t: torch.Tensor,
        prop_t: torch.Tensor,
        vis_valid_t: torch.Tensor,
        occ_age_t: torch.Tensor,
        tac_t: torch.Tensor,
        h_prev=None,
    ):
        out, h_next = self.forward_seq(img_t, prop_t, vis_valid_t, occ_age_t, tac_t, h_prev=h_prev)
        act = self.act_norm.decode(out["pred_n"][:, -1, :])
        gate_val = float(out["touch_gate_mean"].item())
        return act, gate_val, h_next


class RGBPyramidRecurrentModel(nn.Module):
    """Official-route RGB Multi-Scale Causal Recurrent Pyramid with Bidirectional Gradient Firewall & Zero-Residual FiLM."""

    def __init__(
        self,
        num_views: int,
        prop_dim: int,
        eef_dim: int,
        act_dim: int,
        use_tactile: bool = True,
        hidden: int = 1000,
        c_pyr: int = 256,
        macro_latent_dim: int = 64,
        crop_size: int = 76,
        disable_touch_gate: bool = False,
        disable_stop_grad: bool = False,
    ):
        super().__init__()
        self.arm_name = "rgb_pyramid_rnn_vt" if use_tactile else "rgb_pyramid_rnn_v"
        self.is_rnn = True
        self.is_pyramid_rnn = True
        self.use_tactile = use_tactile
        self.disable_touch_gate = bool(disable_touch_gate)
        self.disable_stop_grad = bool(disable_stop_grad)
        self.num_views = num_views
        self.prop_dim = prop_dim
        self.eef_dim = eef_dim
        self.act_dim = act_dim
        self.hidden = hidden
        self.c_pyr = c_pyr
        self.macro_latent_dim = macro_latent_dim
        self.win_len = 1
        self.chunk_len = 1

        self.prop_norm = FixedNormalizer(prop_dim)
        self.eef_norm = FixedNormalizer(eef_dim)
        self.act_norm = FixedNormalizer(act_dim)

        self.vis_enc = MultiViewResNet18Encoder(num_views=num_views, out_dim_per_view=64, crop_size=crop_size)
        self.vis_dim = self.vis_enc.out_dim
        self.subgoal_dim = eef_dim + self.vis_dim
        ctx_dim = prop_dim + self.vis_dim + 2

        # ---- PART A: Multi-Scale Causal Recurrent Perception-Planning Pyramid ----
        # Strictly reads z_vis.detach() so Part A losses never corrupt ResNet18.
        self.touch_pyr = GatedBimanualTouchEncoder(ctx_dim=ctx_dim, enabled=use_tactile, disable_gate=self.disable_touch_gate)
        self.pyr_stem = nn.Sequential(
            nn.Linear(ctx_dim + TOUCH_EMBED_DIM, c_pyr),
            nn.LayerNorm(c_pyr),
            nn.SiLU(),
        )

        # Level L2: Fast Contact Physics Core (GRU + DWM head)
        self.gru_l2 = nn.GRU(c_pyr, c_pyr, batch_first=True)
        self.ln_l2 = nn.LayerNorm(c_pyr)
        dwm_in = c_pyr + prop_dim + self.vis_dim + act_dim
        dwm_out = prop_dim + self.vis_dim + (PADS * CHANNELS if use_tactile else 0)
        self.head_l2_dwm = nn.Sequential(
            nn.Linear(dwm_in, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Linear(256, dwm_out),
        )
        nn.init.zeros_(self.head_l2_dwm[-1].weight)
        nn.init.zeros_(self.head_l2_dwm[-1].bias)

        # Level L3: Mid-Scale Occlusion Belief Filter & Phase Gate (PyTorch GRU gates: [r, z, n])
        self.gru_l3 = nn.GRU(c_pyr, c_pyr, batch_first=True)
        with torch.no_grad():
            self.gru_l3.bias_hh_l0[c_pyr : 2 * c_pyr].fill_(0.5)
        self.ln_l3 = nn.LayerNorm(c_pyr)
        self.head_l3_occ_delta = nn.Sequential(
            nn.Linear(c_pyr, 192),
            nn.LayerNorm(192),
            nn.SiLU(),
            nn.Linear(192, self.vis_dim),
        )
        nn.init.zeros_(self.head_l3_occ_delta[-1].weight)
        nn.init.zeros_(self.head_l3_occ_delta[-1].bias)
        self.head_l3_phase = nn.Sequential(
            nn.Linear(c_pyr, 128),
            nn.SiLU(),
            nn.Linear(128, NUM_STAGES + 2),
        )

        # Level L4: Slow Macro Subgoal Apex
        l4_in = c_pyr + prop_dim + self.vis_dim + NUM_STAGES + 2
        self.l4_proj = nn.Sequential(
            nn.Linear(l4_in, c_pyr),
            nn.LayerNorm(c_pyr),
            nn.SiLU(),
        )
        self.gru_l4 = nn.GRU(c_pyr, c_pyr, batch_first=True)
        with torch.no_grad():
            self.gru_l4.bias_hh_l0[c_pyr : 2 * c_pyr].fill_(1.0)
        self.ln_l4 = nn.LayerNorm(c_pyr)
        self.head_l4_subgoal = nn.Linear(c_pyr, self.subgoal_dim)
        self.head_l4_z = nn.Sequential(
            nn.Linear(c_pyr, macro_latent_dim),
            nn.LayerNorm(macro_latent_dim),
            nn.SiLU(),
        )

        # ---- PART B: L1 High-Frequency Execution Base (Bidirectional Firewall + Zero-Residual FiLM) ----
        self.touch_exec = GatedBimanualTouchEncoder(ctx_dim=ctx_dim, enabled=use_tactile, disable_gate=self.disable_touch_gate)
        self.lstm = nn.LSTM(self.vis_dim + prop_dim + TOUCH_EMBED_DIM, hidden, num_layers=2, batch_first=True)
        pyr_cond_dim = c_pyr + macro_latent_dim + NUM_STAGES + 2 + self.subgoal_dim
        self.topdown_film = nn.Sequential(
            nn.Linear(pyr_cond_dim, 512),
            nn.SiLU(),
            nn.Linear(512, 2 * hidden),
        )
        nn.init.zeros_(self.topdown_film[-1].weight)
        nn.init.zeros_(self.topdown_film[-1].bias)
        self.head = nn.Linear(hidden, act_dim)

    def predict_dwm_from_l2(
        self,
        e2: torch.Tensor,
        prop_n: torch.Tensor,
        z_vis_hat: torch.Tensor,
        act_n: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        y = self.head_l2_dwm(torch.cat([e2, prop_n, z_vis_hat, act_n], dim=-1))
        d_prop = y[..., : self.prop_dim]
        d_zvis = y[..., self.prop_dim : self.prop_dim + self.vis_dim]
        if not self.use_tactile:
            return d_prop, d_zvis, None
        tac_logits = y[..., self.prop_dim + self.vis_dim :].reshape(*y.shape[:-1], PADS, CHANNELS)
        return d_prop, d_zvis, tac_logits

    def forward_seq(
        self,
        imgs_seq: torch.Tensor,
        prop_seq: torch.Tensor,
        vis_valid_seq: torch.Tensor,
        occ_age_seq: torch.Tensor,
        tac_seq: torch.Tensor,
        state=None,
        z_vis_override: Optional[torch.Tensor] = None,
    ):
        h1, h2, h3, h4 = (None, None, None, None) if state is None else state
        z_vis = self.vis_enc(imgs_seq) if z_vis_override is None else z_vis_override
        p_n = self.prop_norm.encode(prop_seq)

        # Part A: Perception-Planning Pyramid (strictly detached visual input unless disable_stop_grad=True)
        def _sg(x: torch.Tensor) -> torch.Tensor:
            return x if self.disable_stop_grad else x.detach()

        z_vis_det = _sg(z_vis)
        ctx_a = torch.cat([p_n, z_vis_det, vis_valid_seq, occ_age_seq], dim=-1)
        t_pyr, gate_pyr = self.touch_pyr(tac_seq, ctx_a)
        t_pyr = F.dropout(t_pyr, p=0.15, training=self.training)
        h0 = self.pyr_stem(torch.cat([ctx_a, t_pyr], dim=-1))

        e2_raw, h2_next = self.gru_l2(h0, h2)
        e2 = self.ln_l2(e2_raw)

        e3_raw, h3_next = self.gru_l3(e2, h3)
        e3 = self.ln_l3(e3_raw)
        dv_occ = self.head_l3_occ_delta(e3)
        z_vis_hat = vis_valid_seq * z_vis_det + (1.0 - vis_valid_seq) * (z_vis_det + dv_occ)

        ph = self.head_l3_phase(e3)
        stage_logits = ph[..., :NUM_STAGES]
        hold_logits = ph[..., NUM_STAGES : NUM_STAGES + 1]
        slip_logits = ph[..., NUM_STAGES + 1 : NUM_STAGES + 2]
        p_stage = F.softmax(stage_logits, dim=-1)
        p_hold = torch.sigmoid(hold_logits)
        p_slip = torch.sigmoid(slip_logits)

        l4_in = self.l4_proj(torch.cat([e3, p_n, _sg(z_vis_hat), p_stage, p_hold, p_slip], dim=-1))
        e4_raw, h4_next = self.gru_l4(l4_in, h4)
        e4 = self.ln_l4(e4_raw)
        subgoal_hat = self.head_l4_subgoal(e4)
        z_macro = self.head_l4_z(e4)

        # Part B: L1 Execution Base (Bidirectional Firewall: Part A detached before L1!)
        z_vis_l1 = vis_valid_seq * z_vis + (1.0 - vis_valid_seq) * _sg(z_vis_hat)
        ctx_l1 = torch.cat([p_n, _sg(z_vis_l1), vis_valid_seq, occ_age_seq], dim=-1)
        t_exec, gate_exec = self.touch_exec(tac_seq, ctx_l1)
        t_exec = F.dropout(t_exec, p=0.15, training=self.training)
        lstm_out, h1_next = self.lstm(torch.cat([z_vis_l1, p_n, t_exec], dim=-1), h1)

        pyr_cond = torch.cat(
            [_sg(e2), _sg(z_macro), _sg(p_stage), _sg(p_hold), _sg(p_slip), _sg(subgoal_hat)],
            dim=-1,
        )
        gamma, beta = self.topdown_film(pyr_cond).chunk(2, dim=-1)
        h_mod = lstm_out * (1.0 + 0.25 * torch.tanh(gamma)) + 0.25 * beta
        pred_n = self.head(h_mod)

        return {
            "pred_n": pred_n,
            "e2": e2,
            "prop_n": p_n,
            "z_vis_hat": z_vis_hat,
            "stage_logits": stage_logits,
            "hold_logits": hold_logits,
            "slip_logits": slip_logits,
            "subgoal_hat": subgoal_hat,
            "touch_gate_mean": 0.5 * (gate_pyr.mean() + gate_exec.mean()),
            "touch_gate_seq": 0.5 * (gate_pyr + gate_exec),
        }, (h1_next, h2_next, h3_next, h4_next)

    @torch.no_grad()
    def step(
        self,
        img_t: torch.Tensor,
        prop_t: torch.Tensor,
        vis_valid_t: torch.Tensor,
        occ_age_t: torch.Tensor,
        tac_t: torch.Tensor,
        state=None,
    ):
        out, next_state = self.forward_seq(img_t, prop_t, vis_valid_t, occ_age_t, tac_t, state=state)
        act = self.act_norm.decode(out["pred_n"][:, -1, :])
        gate_val = float(out["touch_gate_mean"].item())
        return act, gate_val, next_state


def build_rgb_model(
    arm: str,
    num_views: int,
    prop_dim: int,
    eef_dim: int,
    act_dim: int,
    win_len: int = 8,
    chunk_len: int = 16,
    crop_size: int = 76,
    disable_touch_gate: bool = False,
    disable_stop_grad: bool = False,
) -> nn.Module:
    if arm == "rgb_bc_rnn":
        return RGBBCRNNModel(num_views=num_views, prop_dim=prop_dim, act_dim=act_dim, hidden=1000, crop_size=crop_size)
    if arm == "rgb_bc_rnn_vt":
        return RGBBCRNNVisuoTacModel(num_views=num_views, prop_dim=prop_dim, act_dim=act_dim, hidden=1000, crop_size=crop_size)
    if arm == "rgb_pyramid_rnn_v":
        return RGBPyramidRecurrentModel(
            num_views=num_views, prop_dim=prop_dim, eef_dim=eef_dim, act_dim=act_dim,
            use_tactile=False, hidden=1000, crop_size=crop_size,
            disable_touch_gate=disable_touch_gate, disable_stop_grad=disable_stop_grad,
        )
    if arm == "rgb_pyramid_rnn_vt":
        return RGBPyramidRecurrentModel(
            num_views=num_views, prop_dim=prop_dim, eef_dim=eef_dim, act_dim=act_dim,
            use_tactile=True, hidden=1000, crop_size=crop_size,
            disable_touch_gate=disable_touch_gate, disable_stop_grad=disable_stop_grad,
        )
    if arm == "rgb_flat_flow_vision":
        return RGBFlatFlowModel(
            num_views=num_views, prop_dim=prop_dim, act_dim=act_dim,
            win_len=win_len, chunk_len=chunk_len, crop_size=crop_size,
        )
    if arm == "rgb_pyramid_vision":
        return RGBPyramidVisuoTacModel(
            num_views=num_views, prop_dim=prop_dim, eef_dim=eef_dim, act_dim=act_dim,
            use_tactile=False, win_len=win_len, chunk_len=chunk_len, crop_size=crop_size,
        )
    if arm == "rgb_pyramid_visuotactile":
        return RGBPyramidVisuoTacModel(
            num_views=num_views, prop_dim=prop_dim, eef_dim=eef_dim, act_dim=act_dim,
            use_tactile=True, win_len=win_len, chunk_len=chunk_len, crop_size=crop_size,
        )
    raise ValueError(f"Unknown RGB arm: {arm}")
