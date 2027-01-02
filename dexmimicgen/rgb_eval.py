"""Standalone EGL closed-loop evaluator for official-route RGB policies (ZERO privileged object state!).

Key invariants:
  - Uses spawn multiprocessing context (never forks after CUDA/EGL init).
  - Applies verified flip_vertical stored inside checkpoint metadata.
  - Real pixel occlusion condition freezes RGB frames during steps [45..95), [135..185), [225..275).
  - Evaluates exact held-out test_demos (or val_demos with --split val), SHA-256 paired.
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import time
from concurrent.futures import ProcessPoolExecutor
from typing import List, Optional, Tuple

import h5py
import numpy as np
import torch

from rgb_visuotac_models import build_rgb_model
from tactile_env import (
    DexHandTactileSensor,
    apply_tactile_mode,
    compute_stage_status,
    extract_proprio,
    make_dexmg_env,
    reset_env_to_demo_state,
    scale_contact_friction,
)
from common import DEFAULT_HORIZONS

# Locked after Step 3 test_rgb_unit.py bit-exact pixel-parity check (mae_flip=0.000 vs mae_raw=71.022).
DEFAULT_FLIP_VERTICAL = True


def extract_rgb_views(obs: dict, cam_keys: List[str], flip_vertical: bool) -> np.ndarray:
    frames = []
    for ck in cam_keys:
        im = obs[ck]
        if flip_vertical:
            im = im[::-1].copy()
        frames.append(im)
    return np.stack(frames, axis=0).astype(np.uint8)  # (V, H, W, 3)


def is_pixel_occluded(condition: str, step: int) -> bool:
    if condition != "occluded":
        return False
    return (45 <= step < 95) or (135 <= step < 185) or (225 <= step < 275)


def load_rgb_checkpoint(ckpt_path: str, device: torch.device):
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_rgb_model(
        arm=ck["arm"],
        num_views=ck["num_views"],
        prop_dim=ck["prop_dim"],
        eef_dim=ck.get("eef_dim", 14),
        act_dim=ck["act_dim"],
        win_len=ck.get("win_len", 8),
        chunk_len=ck.get("chunk_len", 16),
        crop_size=ck.get("crop_size", 76),
        disable_touch_gate=bool(ck.get("disable_touch_gate", False)),
        disable_stop_grad=bool(ck.get("disable_stop_grad", False)),
    ).to(device)
    model.load_state_dict(ck["model_state"])
    model.eval()
    return model, ck


@torch.no_grad()
def _eval_subset_rgb(task_args) -> List[Tuple[int, dict]]:
    (
        ckpt_path,
        hdf5_path,
        env_name,
        indexed_demos,
        condition,
        tactile_mode,
        max_steps,
        exec_horizon,
        n_flow_steps,
        n_dwm_cand,
        friction_scale,
    ) = task_args

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, ck = load_rgb_checkpoint(ckpt_path, device)
    cam_keys = list(ck["cam_keys"])
    flip_v = bool(ck.get("flip_vertical", DEFAULT_FLIP_VERTICAL))
    is_rnn = bool(getattr(model, "is_rnn", False))
    is_pyr_rnn = bool(getattr(model, "is_pyramid_rnn", False))
    uses_tac = bool(getattr(model, "use_tactile", False))
    is_pyr = bool(getattr(model, "is_pyramid", False))
    win_len = int(model.win_len)

    env, _ = make_dexmg_env(
        hdf5_path,
        has_offscreen_renderer=True,
        use_camera_obs=True,
        camera_heights=84,
        camera_widths=84,
        render_gpu_device_id=0,
    )
    sensor = DexHandTactileSensor(env)

    out_records = []
    with h5py.File(hdf5_path, "r") as hf:
        for ei, dname in indexed_demos:
            torch.manual_seed(20000 + ei)
            rng = np.random.default_rng(10000 + ei)
            grp = hf["data"][dname]
            init_state = grp["states"][0]
            model_xml = grp.attrs.get("model_file", None)
            ep_meta = grp.attrs.get("ep_meta", None)

            sha = reset_env_to_demo_state(env, init_state, model_xml=model_xml, ep_meta=ep_meta)
            if condition == "low_friction":
                scale_contact_friction(env, friction_scale)

            tac_hist = sensor.reset()
            obs = env._get_observations(force_update=True)
            img_live = extract_rgb_views(obs, cam_keys, flip_v)
            frozen_img = img_live.copy()
            img_obs = img_live
            vis_valid = 1.0
            occ_age = 0.0

            prop = extract_proprio(obs, env_name)
            tac_in = apply_tactile_mode(tac_hist, tactile_mode)

            buf_i = [img_obs.copy() for _ in range(win_len)]
            buf_p = [prop.copy() for _ in range(win_len)]
            buf_vv = [np.array([vis_valid], dtype=np.float32) for _ in range(win_len)]
            buf_oa = [np.array([occ_age], dtype=np.float32) for _ in range(win_len)]
            buf_t = [tac_in.copy() for _ in range(win_len)]

            h_lstm = None
            cached_chunk = None
            chunk_idx = exec_horizon
            prev_pred_stage = 0

            ever_stages = [False, False, False, False]
            steps_to_success = -1
            prev_holding = False
            ever_slipped = False
            recovered_after_slip = False
            stage_correct = 0
            stage_total = 0
            early_replans = 0
            gate_vals = []
            contact_pads_sum = 0.0

            for t in range(max_steps):
                st_before = compute_stage_status(env, env_name, sensor)
                if is_rnn:
                    it = torch.from_numpy(img_obs[None, None]).to(device)
                    pt = torch.from_numpy(prop[None, None]).to(device)
                    if is_pyr_rnn:
                        vvt = torch.tensor([[[vis_valid]]], dtype=torch.float32, device=device)
                        oat = torch.tensor([[[occ_age]]], dtype=torch.float32, device=device)
                        tt = torch.from_numpy(tac_in[None, None]).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            out, h_lstm = model.forward_seq(it, pt, vvt, oat, tt, state=h_lstm)
                        pred_stage = int(out["stage_logits"][0, -1].argmax().item())
                        stage_total += 1
                        if pred_stage == st_before.active_stage:
                            stage_correct += 1
                        if uses_tac:
                            gate_vals.append(float(out["touch_gate_mean"].item()))
                        act_t = model.act_norm.decode(out["pred_n"][:, -1, :])
                    elif uses_tac:
                        vvt = torch.tensor([[[vis_valid]]], dtype=torch.float32, device=device)
                        oat = torch.tensor([[[occ_age]]], dtype=torch.float32, device=device)
                        tt = torch.from_numpy(tac_in[None, None]).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            act_t, gate_val, h_lstm = model.step(it, pt, vvt, oat, tt, h_prev=h_lstm)
                        gate_vals.append(gate_val)
                    else:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            act_t, h_lstm = model.step(it, pt, h_prev=h_lstm)
                    act = np.clip(act_t[0].float().cpu().numpy(), -3.2, 3.2).astype(np.float32)
                else:
                    need_replan = (cached_chunk is None) or (chunk_idx >= exec_horizon)
                    if is_pyr and (not need_replan) and (chunk_idx >= 2) and (chunk_idx % 2 == 0):
                        iw = torch.from_numpy(np.stack(buf_i)[None]).to(device)
                        pw = torch.from_numpy(np.stack(buf_p)[None]).to(device)
                        vvw = torch.from_numpy(np.stack(buf_vv)[None]).to(device)
                        oaw = torch.from_numpy(np.stack(buf_oa)[None]).to(device)
                        tw = torch.from_numpy(np.stack(buf_t)[None]).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            enc_chk = model.encode_pyramid(iw, pw, vvw, oaw, tw)
                        ps = int(enc_chk["stage_logits"][0].argmax().item())
                        slp = float(enc_chk["p_slip"][0, 0].item())
                        if (ps != prev_pred_stage) or (slp > 0.45):
                            need_replan = True
                            early_replans += 1

                    if need_replan:
                        iw = torch.from_numpy(np.stack(buf_i)[None]).to(device)
                        pw = torch.from_numpy(np.stack(buf_p)[None]).to(device)
                        vvw = torch.from_numpy(np.stack(buf_vv)[None]).to(device)
                        oaw = torch.from_numpy(np.stack(buf_oa)[None]).to(device)
                        tw = torch.from_numpy(np.stack(buf_t)[None]).to(device)
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            out = model.predict_chunk(
                                iw, pw, vvw, oaw, tw,
                                n_steps=n_flow_steps,
                                n_dwm_candidates=n_dwm_cand if is_pyr else 1,
                            )
                        if is_pyr:
                            pred_stage = int(out["stage_logits"][0].argmax().item())
                            prev_pred_stage = pred_stage
                            stage_total += 1
                            if pred_stage == st_before.active_stage:
                                stage_correct += 1
                            gate_vals.append(float(out["touch_gate_mean"].item()))
                        cached_chunk = out["action_chunk"][0].float().cpu().numpy()
                        chunk_idx = 0

                    act = np.clip(cached_chunk[chunk_idx], -3.2, 3.2).astype(np.float32)
                    chunk_idx += 1

                obs, _, _, _ = env.step(act)
                tac_hist = sensor.read()
                img_live = extract_rgb_views(obs, cam_keys, flip_v)
                if is_pixel_occluded(condition, t + 1):
                    # Real pixel occlusion: hold last valid RGB frame with slight sensor jitter
                    jitter = rng.integers(-2, 3, size=frozen_img.shape, dtype=np.int16)
                    img_obs = np.clip(frozen_img.astype(np.int16) + jitter, 0, 255).astype(np.uint8)
                    vis_valid = 0.0
                    occ_age = min(occ_age + (1.0 / 50.0), 1.5)
                else:
                    frozen_img = img_live.copy()
                    img_obs = img_live
                    vis_valid = 1.0
                    occ_age = 0.0

                prop = extract_proprio(obs, env_name)
                tac_in = apply_tactile_mode(tac_hist, tactile_mode)
                buf_i.pop(0); buf_i.append(img_obs.copy())
                buf_p.pop(0); buf_p.append(prop.copy())
                buf_vv.pop(0); buf_vv.append(np.array([vis_valid], dtype=np.float32))
                buf_oa.pop(0); buf_oa.append(np.array([occ_age], dtype=np.float32))
                buf_t.pop(0); buf_t.append(tac_in.copy())

                st = compute_stage_status(env, env_name, sensor)
                for si in range(4):
                    if st.stage_flags[si]:
                        ever_stages[si] = True
                contact_pads_sum += float((tac_hist[-1, :, 0] > 0.5).sum())

                if prev_holding and (not st.holding_obj) and (not ever_stages[2]) and (not ever_stages[3]):
                    ever_slipped = True
                if ever_slipped and (st.holding_obj or ever_stages[3]):
                    recovered_after_slip = True
                prev_holding = st.holding_obj

                if ever_stages[3]:
                    steps_to_success = t + 1
                    break

            out_records.append(
                (
                    ei,
                    {
                        "demo": dname,
                        "initial_sha256": sha,
                        "s1": bool(ever_stages[0]),
                        "s2": bool(ever_stages[1]),
                        "s3": bool(ever_stages[2]),
                        "s4_success": bool(ever_stages[3]),
                        "steps_to_success": int(steps_to_success),
                        "ever_slipped": bool(ever_slipped),
                        "recovered_after_slip": bool(recovered_after_slip),
                        "stage_acc": float(stage_correct / max(stage_total, 1)) if stage_total else 0.0,
                        "early_replans": int(early_replans),
                        "mean_touch_gate": float(np.mean(gate_vals)) if gate_vals else 0.0,
                        "mean_contact_pads": float(contact_pads_sum / max(t + 1, 1)),
                    },
                )
            )

    env.close()
    return out_records


def evaluate_rgb(
    ckpt_path: str,
    manifest_path: str,
    split: str = "test",
    condition: str = "normal",
    tactile_mode: str = "normal",
    n_episodes: int = 50,
    exec_horizon: int = 4,
    n_flow_steps: int = 10,
    n_dwm_cand: int = 4,
    friction_scale: float = 0.55,
    workers: int = 2,
    max_steps: int = 0,
) -> dict:
    t0 = time.time()
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    manifest = json.load(open(manifest_path))
    env_name = manifest["env_name"]
    hdf5_path = manifest["source_hdf5"]
    demos_key = "test_demos" if split == "test" else "val_demos"
    demos = manifest[demos_key][:n_episodes]
    if max_steps <= 0:
        max_steps = DEFAULT_HORIZONS.get(env_name, 450)

    indexed = list(enumerate(demos))
    n_w = min(max(1, workers), len(indexed))
    tasks = [
        (
            ckpt_path,
            hdf5_path,
            env_name,
            indexed[i::n_w],
            condition,
            tactile_mode,
            max_steps,
            exec_horizon,
            n_flow_steps,
            n_dwm_cand,
            friction_scale,
        )
        for i in range(n_w)
        if indexed[i::n_w]
    ]

    all_idx = []
    if len(tasks) == 1:
        all_idx.extend(_eval_subset_rgb(tasks[0]))
    else:
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(max_workers=len(tasks), mp_context=ctx) as ex:
            for r in ex.map(_eval_subset_rgb, tasks):
                all_idx.extend(r)
    all_idx.sort(key=lambda x: x[0])
    eps = [r for _, r in all_idx]

    n = len(eps)
    n_slip = sum(r["ever_slipped"] for r in eps)
    n_rec = sum(r["recovered_after_slip"] for r in eps)
    succ_steps = [r["steps_to_success"] for r in eps if r["s4_success"]]
    return {
        "version": "rgb_official_resnet18_spatialsoftmax_v1",
        "split": split,
        "env_name": env_name,
        "arm": ck["arm"],
        "seed": ck["seed"],
        "condition": condition,
        "tactile_mode": tactile_mode,
        "exec_horizon": int(exec_horizon),
        "max_steps": int(max_steps),
        "flip_vertical": bool(ck.get("flip_vertical", DEFAULT_FLIP_VERTICAL)),
        "n_episodes": n,
        "s1_rate": round(sum(r["s1"] for r in eps) / n, 4),
        "s2_rate": round(sum(r["s2"] for r in eps) / n, 4),
        "s3_rate": round(sum(r["s3"] for r in eps) / n, 4),
        "success_rate": round(sum(r["s4_success"] for r in eps) / n, 4),
        "s4_count": int(sum(r["s4_success"] for r in eps)),
        "slip_episodes": int(n_slip),
        "slip_recovered": int(n_rec),
        "slip_recovery_rate": round(n_rec / n_slip, 4) if n_slip > 0 else None,
        "mean_stage_acc": round(float(np.mean([r["stage_acc"] for r in eps])), 4),
        "mean_early_replans": round(float(np.mean([r["early_replans"] for r in eps])), 2),
        "mean_touch_gate": round(float(np.mean([r["mean_touch_gate"] for r in eps])), 4),
        "mean_steps_success": round(float(np.mean(succ_steps)), 1) if succ_steps else None,
        "elapsed_s": round(time.time() - t0, 1),
        "episodes": eps,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--conditions", nargs="+", default=["normal", "occluded", "low_friction"])
    ap.add_argument("--tactile_modes", nargs="+", default=["normal"])
    ap.add_argument("--n_episodes", type=int, default=50)
    ap.add_argument("--exec_horizon", type=int, default=4)
    ap.add_argument("--n_flow_steps", type=int, default=10)
    ap.add_argument("--n_dwm_cand", type=int, default=4)
    ap.add_argument("--friction_scale", type=float, default=0.55)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--max_steps", type=int, default=0)
    args = ap.parse_args()

    all_res = {}
    for cond in args.conditions:
        for tmode in args.tactile_modes:
            key = f"{cond}__{tmode}"
            res = evaluate_rgb(
                ckpt_path=args.ckpt,
                manifest_path=args.manifest,
                split=args.split,
                condition=cond,
                tactile_mode=tmode,
                n_episodes=args.n_episodes,
                exec_horizon=args.exec_horizon,
                n_flow_steps=args.n_flow_steps,
                n_dwm_cand=args.n_dwm_cand,
                friction_scale=args.friction_scale,
                workers=args.workers,
                max_steps=args.max_steps,
            )
            all_res[key] = res
            print(
                f"[EVAL-RGB] {res['env_name']} | {res['arm']:24s} s{res['seed']} | {args.split} | {key:22s} | "
                f"S1={res['s1_rate']*100:5.1f}% S2={res['s2_rate']*100:5.1f}% S3={res['s3_rate']*100:5.1f}% "
                f"SR={res['success_rate']*100:5.1f}% ({res['s4_count']}/{res['n_episodes']}) "
                f"st_acc={res['mean_stage_acc']*100:4.1f}% gate={res['mean_touch_gate']:.2f} "
                f"er={res['mean_early_replans']:.1f} eh={args.exec_horizon} ({res['elapsed_s']}s)",
                flush=True,
            )

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    tmp_path = f"{args.out_json}.{os.getpid()}.tmp"
    with open(tmp_path, "w") as f:
        json.dump(all_res, f, indent=2)
    os.replace(tmp_path, args.out_json)


if __name__ == "__main__":
    main()
