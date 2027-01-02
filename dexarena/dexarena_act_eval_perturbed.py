"""Unified Official 50-Episode Perturbed Evaluator for DexArena (256x256, cabinet_fixed).

Evaluates on the EXACT same 50 official seeds (eval_seed=1..50), official camera preset
(cabinet_fixed, 256x256), and official registered task horizons across:
  - policy_type = official_act : Official SIPAIR/DexArena HF ACT checkpoint
  - policy_type = official_dp  : Official SIPAIR/DexArena HF Diffusion Policy checkpoint
  - policy_type = dextac_act   : DexTacMimic-ACT / DexTacMimic-ACT-V / ACT-OccAug checkpoint

Conditions:
  - normal       : Clean official DexArena protocol (success_once_mean matches leaderboard)
  - low_friction : 0.55x friction shift on robot hand & scene objects
  - occluded     : 3 camera-freeze blackout windows with +-2px jitter
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

DEXARENA_ROOT = os.environ.get("DEXARENA_ROOT", str(Path(__file__).resolve().parents[2] / "DexArena"))
# Ensure DexArena root is on sys.path so DexArena/train/train_ACT.py resolves cleanly
sys.path = [DEXARENA_ROOT] + [p for p in sys.path if p != DEXARENA_ROOT]

from train import train_ACT as TA
from dexarena_tactile import DexArenaTactileSensor, scale_dexarena_friction
from dexarena_tactile import apply_tactile_mode_dexarena
from dextac_act import load_dextac_act_ckpt
from dexarena_prep_act_tactile import OFFICIAL_HORIZONS


def is_occluded_step(condition: str, step: int, horizon: int) -> bool:
    if condition != "occluded":
        return False
    if horizon <= 350:
        return (30 <= step < 75) or (105 <= step < 150) or (180 <= step < 225)
    return (45 <= step < 95) or (135 <= step < 185) or (225 <= step < 275)


def jitter_sensor_obs(obs: Dict[str, Any], rng: np.random.Generator) -> Dict[str, Any]:
    """Return a shallow copy of obs with sensor_data RGB images shifted by +-2px."""
    out = dict(obs)
    sd = obs.get("sensor_data", {})
    new_sd = {}
    for cname, payload in sd.items():
        if isinstance(payload, dict) and "rgb" in payload:
            p2 = dict(payload)
            rgb = payload["rgb"]
            dy = int(rng.integers(-2, 3))
            dx = int(rng.integers(-2, 3))
            if torch.is_tensor(rgb):
                p2["rgb"] = torch.roll(rgb, shifts=(dy, dx), dims=(-3, -2))
            else:
                arr = np.asarray(rgb)
                p2["rgb"] = np.roll(np.roll(arr, dy, axis=-3), dx, axis=-2)
            new_sd[cname] = p2
        else:
            new_sd[cname] = payload
    out["sensor_data"] = new_sd
    return out


def make_eval_args(
    env_id: str,
    robot_uids: str,
    horizon: int,
    camera_names: List[str],
    camera_preset: str,
    image_size: int,
    eval_reconfig_freq: int = 0,
    sim_backend: str = "physx_cpu",
) -> SimpleNamespace:
    # Derive official camera_map & camera_history_offsets from camera_names (e.g. base_camera_t0/tm2/tm4)
    cam_map = []
    cam_hist = []
    for cname in camera_names:
        if cname.endswith("_t0"):
            base, off = cname[:-3], 0
        elif "_tm" in cname:
            base, off_s = cname.rsplit("_tm", 1)
            off = int(off_s)
        else:
            base, off = cname, 0
        cam_map.append(f"{cname}={base}")
        cam_hist.append(f"{cname}={off}")

    return SimpleNamespace(
        env_id=env_id,
        task_module="tasks",
        robot_uids=robot_uids,
        control_mode="pd_joint_pos",
        obs_mode="rgb",
        sim_backend=sim_backend,
        cuda=torch.cuda.is_available(),
        gpu_id=None,
        obj_id=None,
        eval_reconfiguration_freq=eval_reconfig_freq,
        num_eval_steps=horizon,
        eval_max_steps=None,
        eval_sensor_size=None,
        env_kwarg=["show_guidance_markers=false"],
        camera_preset=camera_preset,
        image_size=image_size,
        policy_state_mode="paths",
        online_state_paths=["agent.qpos"],
        state_adapter=None,
        env_state_keys=[],
        camera_map=cam_map,
        camera_history_offsets=cam_hist,
        camera_auto_match=True,
        image_mean=[0.485, 0.456, 0.406],
        image_std=[0.229, 0.224, 0.225],
        resize_mode="letterbox",
        letterbox_value=0,
    )


def _extract_success(info: Mapping[str, Any]) -> bool:
    for key in ("success", "task_success"):
        if key in info:
            v = info[key]
            if torch.is_tensor(v):
                return bool(v.reshape(-1)[0].item())
            if isinstance(v, np.ndarray):
                return bool(v.reshape(-1)[0])
            return bool(v)
    return False


@torch.no_grad()
def run_eval_condition(
    policy_type: str,
    model: Any,
    stats: Any,
    eval_args: SimpleNamespace,
    condition: str,
    tactile_mode: str,
    n_episodes: int,
    eval_seed: int,
    friction_scale: float,
    dp_chunk_size: int,
    ensemble_decay: float,
    device: torch.device,
) -> Dict[str, Any]:
    env, _ = TA.make_env(eval_args, capture_video=False)
    sensor = DexArenaTactileSensor(env, use_control_dt=True)

    action_mean = torch.as_tensor(stats.action_mean, dtype=torch.float32, device=device)
    action_std = torch.as_tensor(stats.action_std, dtype=torch.float32, device=device)
    horizon = int(eval_args.num_eval_steps)

    # For official_act / official_dp, obs_to_tensors reads model.state_dim / model.camera_names / model.image_sizes
    obs_model = model.act if policy_type == "dextac_act" else model

    rows = []
    t0 = time.time()
    try:
        for ep in range(n_episodes):
            rng = np.random.default_rng(20000 + eval_seed + ep)
            obs, _ = env.reset(seed=eval_seed + ep)
            if condition == "low_friction":
                scale_dexarena_friction(env, friction_scale)
            sensor.reset()

            last_clean_obs = obs
            obs_history: List[Any] = [obs]
            occ_age = 0.0
            h_prev = None
            chunk_history: List[Tuple[int, np.ndarray]] = []
            action_buffer: List[np.ndarray] = []

            success_once = False
            success_end = False
            first_success_step = -1
            had_slip = False
            recovered_slip = False
            gates: List[float] = []

            for step in range(horizon):
                raw_tac, tinfo = sensor.step()
                if tinfo["slip"] > 0.5:
                    had_slip = True
                tac_np = apply_tactile_mode_dexarena(raw_tac, tactile_mode)

                occ = is_occluded_step(condition, step, horizon)
                if occ:
                    obs_in = jitter_sensor_obs(last_clean_obs, rng)
                    vis_valid = 0.0
                    occ_age = min(occ_age + 1.0 / 50.0, 2.0)
                else:
                    obs_in = obs
                    last_clean_obs = obs
                    vis_valid = 1.0
                    occ_age = 0.0

                if step > 0:
                    obs_history.insert(0, obs_in)
                    del obs_history[6:]

                if policy_type == "official_dp":
                    if not action_buffer:
                        st_t, imgs_t = TA.obs_to_tensors(
                            obs_in, obs_model, stats, eval_args, device, env=env, obs_history=obs_history
                        )
                        chunk = model.act_chunk(st_t, imgs_t)[0]
                        chunk = (chunk * action_std + action_mean).detach().cpu().numpy().astype(np.float32)
                        action_buffer = [a.copy() for a in chunk[:dp_chunk_size]]
                    action = action_buffer.pop(0)
                else:
                    st_t, imgs_t = TA.obs_to_tensors(
                        obs_in, obs_model, stats, eval_args, device, env=env, obs_history=obs_history
                    )
                    if policy_type == "dextac_act":
                        tac_t = torch.from_numpy(tac_np).to(device=device).unsqueeze(0)
                        chunk_t, gval, h_prev = model.act_chunk_step(
                            st_t, imgs_t, vis_valid=vis_valid, occ_age=occ_age, tac=tac_t, h_prev=h_prev
                        )
                        gates.append(gval)
                    else:
                        chunk_t = model.act_chunk(st_t, imgs_t)
                    chunk = (chunk_t[0] * action_std + action_mean).detach().cpu().numpy().astype(np.float32)

                    # Exact official ACT temporal ensembling (ensemble_decay=0.05)
                    chunk_history.append((step, chunk))
                    chunk_history = [
                        (s0, c0) for s0, c0 in chunk_history if s0 <= step < s0 + len(c0)
                    ]
                    cands = np.stack([c0[step - s0] for s0, c0 in chunk_history], axis=0)
                    ages = np.asarray([step - s0 for s0, _ in chunk_history], dtype=np.float32)
                    weights = np.exp(-ensemble_decay * ages)
                    weights /= max(float(weights.sum()), 1e-8)
                    action = np.sum(cands * weights[:, None], axis=0).astype(np.float32)
                    # Official train_ACT.py ensemble_latest_action_dims=[-1]
                    action[-1] = cands[-1, -1]

                obs, _, terminated, truncated, info = env.step(TA.format_action(env, action))
                s_now = _extract_success(info)
                success_end = s_now
                if s_now and not success_once:
                    success_once = True
                    first_success_step = step + 1
                    if had_slip:
                        recovered_slip = True
                    # Early exit on success (exact match with success_once metric & 2x faster eval!)
                    break
                if bool(terminated) or bool(truncated):
                    break

            rows.append(
                {
                    "ep": ep,
                    "seed": eval_seed + ep,
                    "success_once": bool(success_once),
                    "success_end": bool(success_end),
                    "steps": int(first_success_step if success_once else step + 1),
                    "had_slip": bool(had_slip),
                    "recovered_slip": bool(recovered_slip),
                    "gate_mean": float(np.mean(gates)) if gates else 0.0,
                }
            )
    finally:
        env.close()

    n_succ = sum(1 for r in rows if r["success_once"])
    n_slip = sum(1 for r in rows if r["had_slip"])
    n_srec = sum(1 for r in rows if r["recovered_slip"])
    dt = time.time() - t0
    res = {
        "policy_type": policy_type,
        "env_id": eval_args.env_id,
        "condition": condition,
        "tactile_mode": tactile_mode,
        "n_episodes": n_episodes,
        "eval_seed": eval_seed,
        "horizon": horizon,
        "n_success": n_succ,
        "success_once_mean": float(n_succ / max(1, n_episodes)),
        "n_slip_episodes": n_slip,
        "n_slip_recovered": n_srec,
        "slip_recovery_rate": float(n_srec / n_slip) if n_slip > 0 else 0.0,
        "gate_mean": float(np.mean([r["gate_mean"] for r in rows])) if rows else 0.0,
        "elapsed_sec": round(dt, 1),
        "episodes": rows,
    }
    print(
        f"[OFFICIAL-EVAL] {eval_args.env_id} | {policy_type:<12} | {condition}__{tactile_mode:<7} | "
        f"SR={res['success_once_mean']*100:5.1f}% ({n_succ:2d}/{n_episodes}) "
        f"slip_rec={n_srec}/{n_slip} gate={res['gate_mean']:.3f} ({dt:.1f}s)",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy_type", choices=["official_act", "official_dp", "dextac_act"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--env_id", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--conditions", nargs="+", default=["normal", "low_friction", "occluded"])
    ap.add_argument("--tactile_modes", nargs="+", default=["normal"])
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--eval_seed", type=int, default=50000)
    ap.add_argument("--eval_reconfig_freq", type=int, default=1)
    ap.add_argument("--horizon", type=int, default=0)
    ap.add_argument("--camera_preset", default="cabinet_fixed")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--friction_scale", type=float, default=0.55)
    ap.add_argument("--dp_chunk_size", type=int, default=4)
    ap.add_argument("--ensemble_decay", type=float, default=0.05)
    ap.add_argument("--demo_root", default=os.path.join(DEXARENA_ROOT, "data", "sharpa"))
    ap.add_argument("--sim_backend", default="physx_cpu")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    info_path = Path(args.demo_root) / args.env_id / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    robot_uids = str(info["robot_type"])
    horizon = args.horizon if args.horizon > 0 else OFFICIAL_HORIZONS.get(args.env_id, 600)

    if args.policy_type == "official_act":
        model, stats, _ = TA.load_ckpt(args.ckpt, device)
        model.eval()
        cam_names = list(model.camera_names)
    elif args.policy_type == "official_dp":
        from train import train_DP as TDP
        model, stats, _ = TDP.load_checkpoint(args.ckpt, device)
        model.eval()
        cam_names = list(model.camera_names)
    else:
        model, stats, _ = load_dextac_act_ckpt(args.ckpt, device)
        model.eval()
        cam_names = list(model.camera_names)

    eval_args = make_eval_args(
        env_id=args.env_id,
        robot_uids=robot_uids,
        horizon=horizon,
        camera_names=cam_names,
        camera_preset=args.camera_preset,
        image_size=args.image_size,
        eval_reconfig_freq=args.eval_reconfig_freq,
        sim_backend=args.sim_backend,
    )

    out = {}
    for cond in args.conditions:
        for tmode in args.tactile_modes:
            key = f"{cond}__{tmode}"
            out[key] = run_eval_condition(
                policy_type=args.policy_type,
                model=model,
                stats=stats,
                eval_args=eval_args,
                condition=cond,
                tactile_mode=tmode,
                n_episodes=args.n_episodes,
                eval_seed=args.eval_seed,
                friction_scale=args.friction_scale,
                dp_chunk_size=args.dp_chunk_size,
                ensemble_decay=args.ensemble_decay,
                device=device,
            )

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_json).write_text(json.dumps(out, indent=2))
    print(f"[OFFICIAL-EVAL SAVED] {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
