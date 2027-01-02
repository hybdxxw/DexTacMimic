"""Trainer for Official-Route RGB Visuo-Tactile Models (ResNet18+SpatialSoftmax, zero privileged object state).

Supports all 4 input-identical arms:
  - rgb_bc_rnn               : Official DexMimicGen deterministic BC-RNN anchor (2-layer 1000-D LSTM)
  - rgb_flat_flow_vision     : Flat WindowEncoder + FlowActionHead
  - rgb_pyramid_vision       : Full-Resolution Multi-Dilation Pyramid (tac=0)
  - rgb_pyramid_visuotactile : Full Pyramid + 12-pad context-gated tactile + latent/tactile L2 DWM

Closed-loop validation selection runs rgb_eval.py in a clean subprocess (zero EGL/CUDA fork deadlock!).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from rgb_dataset import compute_rgb_stats, load_rgb_dataset, sample_rgb_seq_batch, sample_rgb_window_batch
from rgb_eval import DEFAULT_FLIP_VERTICAL
from rgb_visuotac_models import build_rgb_model
from common import NUM_STAGES, tactile_supervision_loss
from common import set_seed


def compute_rgb_loss(
    model,
    batch: Dict[str, torch.Tensor],
    gate_sparse_w: float = 0.0,
    w_twm: float = 1.0,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if getattr(model, "is_pyramid_rnn", False):
        imgs_extra_list = [batch["imgs_next_last"], batch["imgs_fut_last"]]
        has_clean = batch.get("imgs_clean_seq") is not None
        if has_clean:
            imgs_extra_list.append(batch["imgs_clean_seq"])
        z_vis, z_extra = model.vis_enc.encode_seq_and_targets(
            batch["imgs_seq"], torch.cat(imgs_extra_list, dim=1)
        )
        z_next_seq = torch.cat([z_vis[:, 1:].detach(), z_extra[:, 0:1]], dim=1)
        z_fut_last = z_extra[:, 1]

        out, _ = model.forward_seq(
            batch["imgs_seq"],
            batch["prop_seq"],
            batch["vis_valid_seq"],
            batch["occ_age_seq"],
            batch["tac_seq"],
            z_vis_override=z_vis,
        )
        tgt_n = model.act_norm.encode(batch["act_seq"])
        l_act = F.mse_loss(out["pred_n"], tgt_n)

        prop_next_n = model.prop_norm.encode(batch["prop_next_seq"])
        d_prop, d_zvis, tac_logits = model.predict_dwm_from_l2(
            out["e2"], out["prop_n"], out["z_vis_hat"].detach(), tgt_n
        )
        l_dwm = 0.25 * (
            F.smooth_l1_loss(d_prop, prop_next_n - out["prop_n"], beta=0.1)
            + F.smooth_l1_loss(d_zvis, z_next_seq - z_vis.detach(), beta=0.1)
        )
        l_tac_val = 0.0
        if tac_logits is not None:
            if tuple(tac_logits.shape) != tuple(batch["tac_next_seq"].shape):
                raise ValueError(
                    f"tactile logits {tuple(tac_logits.shape)} != tac_next_seq {tuple(batch['tac_next_seq'].shape)}"
                )
            l_tac = tactile_supervision_loss(tac_logits, batch["tac_next_seq"])
            l_dwm = l_dwm + 0.20 * l_tac
            l_tac_val = float(l_tac.detach().cpu())

        if has_clean:
            z_clean_seq = z_extra[:, 2:]
            occ_mask = batch["vis_valid_seq"][..., 0] < 0.5
            l_vis_filt = (
                F.smooth_l1_loss(out["z_vis_hat"][occ_mask], z_clean_seq[occ_mask], beta=0.05)
                if occ_mask.any()
                else torch.zeros((), device=l_act.device)
            )
        else:
            l_vis_filt = torch.zeros((), device=l_act.device)

        l_stage = F.cross_entropy(out["stage_logits"].reshape(-1, NUM_STAGES), batch["stage_seq"].reshape(-1))
        l_hold = F.binary_cross_entropy_with_logits(out["hold_logits"], batch["hold_seq"])
        l_slip = F.binary_cross_entropy_with_logits(
            out["slip_logits"], batch["slip_seq"], pos_weight=torch.tensor([5.0], device=l_act.device)
        )
        eef_dim = model.eef_dim
        l_sg = F.smooth_l1_loss(
            out["subgoal_hat"][..., :eef_dim], model.eef_norm.encode(batch["future_eef_seq"]), beta=0.05
        ) + F.smooth_l1_loss(out["subgoal_hat"][:, -1, eef_dim:], z_fut_last, beta=0.05)

        loss = l_act + w_twm * l_dwm + 0.80 * l_vis_filt + 0.25 * l_stage + 0.15 * l_hold + 0.15 * l_slip + 0.35 * l_sg
        if gate_sparse_w > 0.0 and getattr(model, "use_tactile", False) and "touch_gate_seq" in out:
            has_contact = (batch["tac_seq"][:, :, -1, :, 0].sum(dim=-1, keepdim=True) > 0.5).float()
            l_gate_sparse = ((1.0 - has_contact) * out["touch_gate_seq"]).mean()
            loss = loss + gate_sparse_w * l_gate_sparse
        with torch.no_grad():
            stage_acc = float((out["stage_logits"].argmax(dim=-1) == batch["stage_seq"]).float().mean().cpu())
            hc = batch["tac_seq"][:, :, -1, :, 0].sum(dim=-1, keepdim=True) > 0.5
            gseq = out["touch_gate_seq"]
            g_free = float(gseq[~hc].mean().cpu()) if (~hc).any() else 0.0
            g_cont = float(gseq[hc].mean().cpu()) if hc.any() else 0.0
        return loss, {
            "total": float(loss.detach().cpu()),
            "l_flow": float(l_act.detach().cpu()),
            "l_dwm": float(l_dwm.detach().cpu()),
            "l_tac": l_tac_val,
            "stage_acc": stage_acc,
            "t_gate": float(out["touch_gate_mean"].detach().cpu()),
            "g_free": g_free,
            "g_cont": g_cont,
        }

    if getattr(model, "is_rnn", False):
        if getattr(model, "use_tactile", False):
            out, _ = model.forward_seq(
                batch["imgs_seq"],
                batch["prop_seq"],
                batch["vis_valid_seq"],
                batch["occ_age_seq"],
                batch["tac_seq"],
            )
            tgt_n = model.act_norm.encode(batch["act_seq"])
            loss = F.mse_loss(out["pred_n"], tgt_n)
            if gate_sparse_w > 0.0 and "touch_gate_seq" in out:
                has_contact = (batch["tac_seq"][:, :, -1, :, 0].sum(dim=-1, keepdim=True) > 0.5).float()
                l_gate_sparse = ((1.0 - has_contact) * out["touch_gate_seq"]).mean()
                loss = loss + gate_sparse_w * l_gate_sparse
            return loss, {
                "total": float(loss.detach().cpu()),
                "l_flow": float(loss.detach().cpu()),
                "stage_acc": 0.0,
                "t_gate": float(out["touch_gate_mean"].detach().cpu()),
            }
        pred_n, _ = model(batch["imgs_seq"], batch["prop_seq"])
        tgt_n = model.act_norm.encode(batch["act_seq"])
        loss = F.mse_loss(pred_n, tgt_n)
        return loss, {"total": float(loss.detach().cpu()), "l_flow": float(loss.detach().cpu()), "stage_acc": 0.0, "t_gate": 0.0}

    if not getattr(model, "is_pyramid", False):
        cond = model.encode(batch["imgs_w"], batch["prop_w"])
        act_tgt_n = model.act_norm.encode(batch["act_chunk"])
        l_flow = model.flow.flow_loss(act_tgt_n, cond)
        return l_flow, {"total": float(l_flow.detach().cpu()), "l_flow": float(l_flow.detach().cpu()), "stage_acc": 0.0, "t_gate": 0.0}

    enc = model.encode_pyramid(
        batch["imgs_w"],
        batch["prop_w"],
        batch["vis_valid_w"],
        batch["occ_age_w"],
        batch["tac_w"],
    )
    act_tgt_n = model.act_norm.encode(batch["act_chunk"])
    l_flow = model.flow.flow_loss(act_tgt_n, enc["cond"])

    # Latent visual targets (detached from visual encoder -> no representation collapse!)
    with torch.no_grad():
        z_next = model.vis_enc(batch["imgs_next"])[:, 0, :].detach()
        z_fut = model.vis_enc(batch["imgs_future"])[:, 0, :].detach()
        occ_mask = batch["vis_valid_w"][:, -1, 0] < 0.5
        z_clean = model.vis_enc(batch["imgs_clean_last"][occ_mask])[:, 0, :].detach() if occ_mask.any() else None

    prop_n = enc["prop_n_last"]
    prop_next_n = model.prop_norm.encode(batch["prop_next"])
    d_prop, d_zvis, tac_logits = model.predict_dwm_from_l2(
        enc["p2"], prop_n, enc["z_vis_hat"].detach(), act_tgt_n[:, 0, :]
    )
    l_dwm = 0.25 * (
        F.smooth_l1_loss(d_prop, prop_next_n - prop_n, beta=0.1)
        + F.smooth_l1_loss(d_zvis, z_next - enc["z_vis_last"].detach(), beta=0.1)
    )
    l_tac_val = 0.0
    if tac_logits is not None:
        l_tac = tactile_supervision_loss(tac_logits, batch["tac_next"])
        l_dwm = l_dwm + 0.20 * l_tac
        l_tac_val = float(l_tac.detach().cpu())

    if occ_mask.any() and z_clean is not None:
        l_vis_filt = F.smooth_l1_loss(enc["z_vis_hat"][occ_mask], z_clean, beta=0.05)
    else:
        l_vis_filt = torch.zeros((), device=l_flow.device)

    l_stage = F.cross_entropy(enc["stage_logits"], batch["stage"])
    l_hold = F.binary_cross_entropy_with_logits(enc["hold_logits"], batch["hold"])
    l_slip = F.binary_cross_entropy_with_logits(
        enc["slip_logits"], batch["slip"], pos_weight=torch.tensor([5.0], device=l_flow.device)
    )
    sg_tgt = torch.cat([model.eef_norm.encode(batch["future_eef"]), z_fut], dim=-1)
    l_sg = F.smooth_l1_loss(enc["subgoal_hat"], sg_tgt, beta=0.05)

    loss = l_flow + l_dwm + 0.80 * l_vis_filt + 0.25 * l_stage + 0.15 * l_hold + 0.15 * l_slip + 0.35 * l_sg
    with torch.no_grad():
        stage_acc = float((enc["stage_logits"].argmax(dim=-1) == batch["stage"]).float().mean().cpu())
    return loss, {
        "total": float(loss.detach().cpu()),
        "l_flow": float(l_flow.detach().cpu()),
        "l_dwm": float(l_dwm.detach().cpu()),
        "l_tac": l_tac_val,
        "stage_acc": stage_acc,
        "t_gate": float(enc["touch_gate_mean"].detach().cpu()),
    }


def eval_closedloop_val_subprocess(
    ckpt_path: str,
    manifest_path: str,
    out_json: str,
    n_episodes: int,
    exec_horizon: int,
    workers: int,
    max_steps: int = 0,
) -> float:
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "rgb_eval.py")
    cmd = [
        sys.executable,
        "-u",
        script,
        "--ckpt", ckpt_path,
        "--manifest", manifest_path,
        "--out_json", out_json,
        "--split", "val",
        "--conditions", "normal",
        "--tactile_modes", "normal",
        "--n_episodes", str(n_episodes),
        "--exec_horizon", str(exec_horizon),
        "--workers", str(workers),
        "--max_steps", str(max_steps),
    ]
    env = os.environ.copy()
    env["MUJOCO_GL"] = "egl"
    env["PYOPENGL_PLATFORM"] = "egl"
    subprocess.run(cmd, check=True, env=env)
    with open(out_json) as f:
        res = json.load(f)
    return float(res["normal__normal"]["success_rate"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_h5", required=True)
    ap.add_argument("--val_h5", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument(
        "--arm",
        required=True,
        choices=[
            "rgb_bc_rnn",
            "rgb_bc_rnn_vt",
            "rgb_pyramid_rnn_v",
            "rgb_pyramid_rnn_vt",
            "rgb_flat_flow_vision",
            "rgb_pyramid_vision",
            "rgb_pyramid_visuotactile",
        ],
    )
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--steps_per_epoch", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=24)
    ap.add_argument("--seq_len", type=int, default=10)
    ap.add_argument("--win_len", type=int, default=8)
    ap.add_argument("--chunk_len", type=int, default=16)
    ap.add_argument("--crop_size", type=int, default=76)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--ema_decay", type=float, default=0.999)
    ap.add_argument("--p_occ", type=float, default=0.0)
    ap.add_argument("--p_tac_drop", type=float, default=0.10)
    ap.add_argument("--gate_sparse_w", type=float, default=0.0)
    ap.add_argument("--w_twm", type=float, default=1.0)
    ap.add_argument("--disable_touch_gate", type=int, default=0)
    ap.add_argument("--disable_stop_grad", type=int, default=0)
    ap.add_argument("--val_every", type=int, default=50)
    ap.add_argument("--val_eps", type=int, default=20)
    ap.add_argument("--exec_horizon", type=int, default=4)
    ap.add_argument("--eval_workers", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=0)
    ap.add_argument("--flip_vertical", type=int, default=int(DEFAULT_FLIP_VERTICAL))
    ap.add_argument("--skip_closedloop", type=int, default=0)
    args = ap.parse_args()

    t0 = time.time()
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    manifest = json.load(open(args.manifest))
    source_hdf5 = str(manifest.get("source_hdf5") or "")
    skip_closedloop = bool(args.skip_closedloop) or manifest.get("dataset") == "dexarena" or not source_hdf5
    assert len(set(manifest["val_demos"]) & set(manifest.get("test_demos") or [])) == 0, "LEAKAGE: val overlaps test!"

    train_ds = load_rgb_dataset(args.train_h5, source_hdf5, split_tag="train")
    val_ds = load_rgb_dataset(args.val_h5, source_hdf5, split_tag="val")
    env_name = train_ds["env_name"]
    flip_v = bool(args.flip_vertical)

    model = build_rgb_model(
        arm=args.arm,
        num_views=train_ds["num_views"],
        prop_dim=train_ds["prop_dim"],
        eef_dim=train_ds["eef_dim"],
        act_dim=train_ds["act_dim"],
        win_len=args.win_len,
        chunk_len=args.chunk_len,
        crop_size=args.crop_size,
        disable_touch_gate=bool(args.disable_touch_gate),
        disable_stop_grad=bool(args.disable_stop_grad),
    ).to(device)

    stats = compute_rgb_stats(train_ds)
    model.prop_norm.set_stats(*[x.to(device) for x in stats["proprio"]])
    model.act_norm.set_stats(*[x.to(device) for x in stats["actions"]])
    if hasattr(model, "eef_norm"):
        model.eef_norm.set_stats(*[x.to(device) for x in stats["eef"]])

    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    is_rnn = bool(getattr(model, "is_rnn", False))
    n_params = sum(p.numel() for p in model.parameters())
    print(
        f"[TRAIN-RGB] env={env_name} arm={args.arm} s{args.seed} views={train_ds['num_views']} "
        f"cams={train_ds['cam_names']} flip_v={flip_v} steps={args.epochs*args.steps_per_epoch:,} "
        f"B={args.batch_size} params={n_params:,} p_occ={args.p_occ} p_tdrop={args.p_tac_drop} eh={args.exec_horizon} "
        f"skip_cl={int(skip_closedloop)}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-5)
    rng_tr = np.random.default_rng(args.seed * 1000 + 31)

    os.makedirs(args.out_dir, exist_ok=True)
    tmp_ckpt = os.path.join(args.out_dir, "_tmp_ema.pt")
    tmp_val_json = os.path.join(args.out_dir, "_tmp_val.json")

    def build_ckpt(state_dict):
        return {
            "version": "rgb_official_resnet18_spatialsoftmax_v1",
            "env_name": env_name,
            "arm": args.arm,
            "seed": args.seed,
            "cam_names": train_ds["cam_names"],
            "cam_keys": train_ds["cam_keys"],
            "num_views": train_ds["num_views"],
            "flip_vertical": flip_v,
            "prop_dim": train_ds["prop_dim"],
            "eef_dim": train_ds["eef_dim"],
            "act_dim": train_ds["act_dim"],
            "win_len": args.win_len,
            "chunk_len": args.chunk_len,
            "crop_size": args.crop_size,
            "p_occ": args.p_occ,
            "p_tac_drop": args.p_tac_drop,
            "w_twm": args.w_twm,
            "disable_touch_gate": bool(args.disable_touch_gate),
            "disable_stop_grad": bool(args.disable_stop_grad),
            "model_state": {k: v.detach().cpu() for k, v in state_dict.items()},
        }

    best_val_sr = -1.0
    best_val_loss = float("inf")
    best_state = copy.deepcopy({k: v.detach().cpu() for k, v in ema_model.state_dict().items()})
    history = []
    saved_checkpoints = []

    needs_pyr_targets = args.arm in ("rgb_bc_rnn_vt", "rgb_pyramid_rnn_v", "rgb_pyramid_rnn_vt")
    for ep in range(1, args.epochs + 1):
        model.train()
        tr_agg: Dict[str, list[float]] = {}
        for _ in range(args.steps_per_epoch):
            if is_rnn:
                batch = sample_rgb_seq_batch(
                    train_ds,
                    batch_size=args.batch_size,
                    seq_len=args.seq_len,
                    rng=rng_tr,
                    p_occ=args.p_occ,
                    augment_tactile=needs_pyr_targets,
                    p_tac_drop=args.p_tac_drop if needs_pyr_targets else 0.0,
                    include_pyramid_targets=needs_pyr_targets,
                    device=device,
                )
            else:
                batch = sample_rgb_window_batch(
                    train_ds,
                    batch_size=args.batch_size,
                    win_len=args.win_len,
                    chunk_len=args.chunk_len,
                    rng=rng_tr,
                    p_occ=args.p_occ,
                    augment_tactile=True,
                    p_tac_drop=args.p_tac_drop,
                    device=device,
                )
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                loss, logs = compute_rgb_loss(
                    model, batch, gate_sparse_w=args.gate_sparse_w, w_twm=args.w_twm
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()

            with torch.no_grad():
                d = args.ema_decay
                for p_ema, p in zip(ema_model.parameters(), model.parameters()):
                    p_ema.data.mul_(d).add_(p.data, alpha=1.0 - d)
                for b_ema, b in zip(ema_model.buffers(), model.buffers()):
                    b_ema.data.copy_(b.data)
            for k, v in logs.items():
                tr_agg.setdefault(k, []).append(v)
        sched.step()

        if ep % args.val_every == 0 or ep == args.epochs:
            ema_model.eval()
            rng_va = np.random.default_rng(args.seed * 1000 + 89)
            va_agg: Dict[str, list[float]] = {}
            with torch.no_grad():
                for _ in range(12):
                    if is_rnn:
                        vb = sample_rgb_seq_batch(
                            val_ds,
                            batch_size=args.batch_size,
                            seq_len=args.seq_len,
                            rng=rng_va,
                            p_occ=args.p_occ,
                            augment_tactile=False,
                            p_tac_drop=0.0,
                            include_pyramid_targets=needs_pyr_targets,
                            device=device,
                        )
                    else:
                        vb = sample_rgb_window_batch(
                            val_ds,
                            batch_size=args.batch_size,
                            win_len=args.win_len,
                            chunk_len=args.chunk_len,
                            rng=rng_va,
                            p_occ=args.p_occ,
                            augment_tactile=False,
                            p_tac_drop=0.0,
                            device=device,
                        )
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        _, vlogs = compute_rgb_loss(
                            ema_model, vb, gate_sparse_w=args.gate_sparse_w, w_twm=args.w_twm
                        )
                    for k, v in vlogs.items():
                        va_agg.setdefault(k, []).append(v)
            tr_m = {k: float(np.mean(v)) for k, v in tr_agg.items()}
            va_m = {k: float(np.mean(v)) for k, v in va_agg.items()}

            epoch_ckpt = os.path.join(args.out_dir, f"ckpt_ep{ep:03d}.pt")
            torch.save(build_ckpt(ema_model.state_dict()), epoch_ckpt)
            saved_checkpoints.append(os.path.basename(epoch_ckpt))
            print(f"  saved {os.path.basename(epoch_ckpt)}", flush=True)

            if skip_closedloop:
                val_sr = 0.0
                improved = va_m["l_flow"] < best_val_loss
            else:
                torch.save(build_ckpt(ema_model.state_dict()), tmp_ckpt)
                val_sr = eval_closedloop_val_subprocess(
                    tmp_ckpt, args.manifest, tmp_val_json,
                    n_episodes=args.val_eps, exec_horizon=args.exec_horizon, workers=args.eval_workers,
                    max_steps=args.max_steps,
                )
                improved = (val_sr > best_val_sr) or (val_sr == best_val_sr and va_m["l_flow"] < best_val_loss)
            if improved:
                best_val_sr = val_sr
                best_val_loss = va_m["l_flow"]
                best_state = copy.deepcopy({k: v.detach().cpu() for k, v in ema_model.state_dict().items()})
                torch.save(build_ckpt(best_state), os.path.join(args.out_dir, "best.pt"))

            rec = {
                "epoch": ep,
                "train_loss": round(tr_m["l_flow"], 4),
                "val_loss": round(va_m["l_flow"], 4),
                "val_st_acc": round(va_m.get("stage_acc", 0.0), 4),
                "val_cl_sr": round(val_sr, 4),
                "gate": round(va_m.get("t_gate", 0.0), 4),
                "gate_free": round(va_m.get("g_free", 0.0), 4),
                "gate_cont": round(va_m.get("g_cont", 0.0), 4),
                "elapsed_s": round(time.time() - t0, 1),
            }
            history.append(rec)
            sr_txt = "skip" if skip_closedloop else f"{val_sr*100:.1f}%"
            print(
                f"  ep {ep:3d}/{args.epochs} | tr={tr_m['l_flow']:.4f} va={va_m['l_flow']:.4f} "
                f"st_acc={va_m.get('stage_acc', 0.0):.3f} gate={va_m.get('t_gate', 0.0):.3f}"
                f"(f={va_m.get('g_free', 0.0):.3f}/c={va_m.get('g_cont', 0.0):.3f}) "
                f"val_cl_sr={sr_txt} t={rec['elapsed_s']:.0f}s",
                flush=True,
            )

    for p in (tmp_ckpt, tmp_val_json):
        if os.path.exists(p):
            os.remove(p)
    torch.save(build_ckpt(best_state), os.path.join(args.out_dir, "best.pt"))
    metrics = {
        "env_name": env_name,
        "arm": args.arm,
        "seed": args.seed,
        "cam_names": train_ds["cam_names"],
        "flip_vertical": flip_v,
        "p_occ": args.p_occ,
        "p_tac_drop": args.p_tac_drop,
        "exec_horizon": args.exec_horizon,
        "best_val_cl_sr": best_val_sr,
        "best_val_loss": best_val_loss,
        "skip_closedloop": skip_closedloop,
        "elapsed_sec": round(time.time() - t0, 1),
        "saved_checkpoints": saved_checkpoints,
        "history": history,
    }
    with open(os.path.join(args.out_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    done_sr = "skip" if skip_closedloop else f"{best_val_sr*100:.1f}%"
    print(f"[DONE-RGB] {env_name}/{args.arm}/s{args.seed} best_val_cl_sr={done_sr} best_val_loss={best_val_loss:.4f} in {metrics['elapsed_sec']}s", flush=True)


if __name__ == "__main__":
    main()
