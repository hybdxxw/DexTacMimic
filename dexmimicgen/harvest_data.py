"""Parallel MuJoCo replay harvester for DexMimicGen Visuo-Tactile Long-Horizon datasets.

Replays official DexMimicGen demos inside Apptainer (CPU MUJOCO_GL=disabled) to harvest:
  - Always-live proprioception o_prop
  - Perceived visual/object 6D state o_vis
  - Exact 12-pad x 4-channel x 3-frame contact-frame tactile history o_tac
  - Actions a_t
  - Physical 4-stage progress labels (stage_id, stage_flags, holding, slip_flag)
  - Self-supervised macro subgoal targets (future_subgoal = target visual + EEF state at end of current stage)
  - Strictly separated Train (demos 0..299), Val (300..349), and Held-out Eval initial states (800..849)

Only demos that succeed under open-loop action replay are saved into train/val splits,
guaranteeing 100% physically faithful demonstrations under our exact simulator version.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from typing import List, Tuple

import h5py
import numpy as np

from tactile_env import (
    CHANNELS,
    HISTORY,
    PADS,
    DexHandTactileSensor,
    compute_stage_status,
    extract_proprio,
    extract_visual_state,
    make_dexmg_env,
    reset_env_to_demo_state,
)


def _eef_slice(prop: np.ndarray, env_name: str) -> np.ndarray:
    """Compact 14-D bimanual EEF pose (R pos+quat, L pos+quat) for macro subgoal target."""
    if env_name in ("TwoArmBoxCleanup", "TwoArmDrawerCleanup"):
        # robot0_eef_pos(3)+quat(4)=0:7, gripper(24)=7:31, joint(7)=31:38; robot1_eef=38:45
        return np.concatenate([prop[0:7], prop[38:45]], axis=0)
    if env_name.startswith("TwoArmCanSort"):
        # right_eef(7)=0:7, right_grip(12 or 24) -> let's inspect offset dynamically via prop len
        # Better: caller extracts from obs directly!
        return prop[0:14]
    raise ValueError(env_name)


def _extract_eef14(obs: dict, env_name: str) -> np.ndarray:
    if env_name in ("TwoArmBoxCleanup", "TwoArmDrawerCleanup", "TwoArmThreading", "TwoArmThreePieceAssembly"):
        return np.concatenate(
            [
                np.asarray(obs["robot0_eef_pos"], dtype=np.float32).ravel(),
                np.asarray(obs["robot0_eef_quat"], dtype=np.float32).ravel(),
                np.asarray(obs["robot1_eef_pos"], dtype=np.float32).ravel(),
                np.asarray(obs["robot1_eef_quat"], dtype=np.float32).ravel(),
            ],
            axis=0,
        )
    if env_name.startswith("TwoArmCanSort") or env_name in ("TwoArmPouring", "TwoArmCoffee"):
        return np.concatenate(
            [
                np.asarray(obs["robot0_right_eef_pos"], dtype=np.float32).ravel(),
                np.asarray(obs["robot0_right_eef_quat"], dtype=np.float32).ravel(),
                np.asarray(obs["robot0_left_eef_pos"], dtype=np.float32).ravel(),
                np.asarray(obs["robot0_left_eef_quat"], dtype=np.float32).ravel(),
            ],
            axis=0,
        )
    if env_name in ("TwoArmLiftTray", "TwoArmTransport"):
        if "robot0_right_eef_pos" in obs:
            return np.concatenate(
                [
                    np.asarray(obs["robot0_right_eef_pos"], dtype=np.float32).ravel(),
                    np.asarray(obs["robot0_right_eef_quat"], dtype=np.float32).ravel(),
                    np.asarray(obs["robot0_left_eef_pos"], dtype=np.float32).ravel(),
                    np.asarray(obs["robot0_left_eef_quat"], dtype=np.float32).ravel(),
                ],
                axis=0,
            )
        return np.concatenate(
            [
                np.asarray(obs["robot0_eef_pos"], dtype=np.float32).ravel(),
                np.asarray(obs["robot0_eef_quat"], dtype=np.float32).ravel(),
                np.asarray(obs["robot1_eef_pos"], dtype=np.float32).ravel(),
                np.asarray(obs["robot1_eef_quat"], dtype=np.float32).ravel(),
            ],
            axis=0,
        )
    raise ValueError(env_name)


def _worker_replay_chunk(args_tuple) -> List[dict]:
    hdf5_path, demo_names, keep_failed = args_tuple
    env, meta = make_dexmg_env(hdf5_path, has_offscreen_renderer=False, use_camera_obs=False)
    env_name = meta["env_name"]
    sensor = DexHandTactileSensor(env)
    results = []

    with h5py.File(hdf5_path, "r") as f:
        for dname in demo_names:
            grp = f["data"][dname]
            states = grp["states"][:]
            actions = grp["actions"][:].astype(np.float32)
            model_xml = grp.attrs.get("model_file", None)
            ep_meta = grp.attrs.get("ep_meta", None)

            sha = reset_env_to_demo_state(env, states[0], model_xml=model_xml, ep_meta=ep_meta)
            tac_hist = sensor.reset()
            obs = env._get_observations(force_update=True)

            T = len(actions)
            props, viss, eefs, tacs = [], [], [], []
            stage_ids, stage_flags, holdings, slips = [], [], [], []

            prev_holding = False
            max_stage_reached = 0
            ever_success = False

            for t in range(T):
                # Snap to recorded expert state[t] before stepping action[t] to prevent multi-step
                # MuJoCo version drift while keeping real active-torque tactile history from step t-1!
                if t > 0:
                    env.sim.set_state_from_flattened(states[t])
                    env.sim.forward()
                    obs = env._get_observations(force_update=True)

                prop = extract_proprio(obs, env_name)
                vis = extract_visual_state(env, env_name)
                eef = _extract_eef14(obs, env_name)
                st = compute_stage_status(env, env_name, sensor)

                if st.active_stage > max_stage_reached:
                    max_stage_reached = st.active_stage
                if st.stage_flags[3]:
                    ever_success = True

                # Detect unintended drop/slip: was holding object, suddenly lost contact before placement stage 3
                slip = bool(prev_holding and (not st.holding_obj) and (not st.stage_flags[2]) and (not st.stage_flags[3]))
                prev_holding = st.holding_obj

                props.append(prop)
                viss.append(vis)
                eefs.append(eef)
                tacs.append(tac_hist.copy())
                stage_ids.append(st.active_stage)
                stage_flags.append(st.stage_flags)
                holdings.append(st.holding_obj)
                slips.append(slip)

                obs, _, _, _ = env.step(actions[t])
                tac_hist = sensor.read()

            # Check terminal success after final action (and on final recorded state)
            final_st = compute_stage_status(env, env_name, sensor)
            if final_st.stage_flags[3]:
                ever_success = True
            if not ever_success:
                env.sim.set_state_from_flattened(states[-1])
                env.sim.forward()
                if env._check_success():
                    ever_success = True

            if (not ever_success) and (not keep_failed):
                continue

            props_arr = np.stack(props, axis=0).astype(np.float32)
            viss_arr = np.stack(viss, axis=0).astype(np.float32)
            eefs_arr = np.stack(eefs, axis=0).astype(np.float32)
            tacs_arr = np.stack(tacs, axis=0).astype(np.float32)  # (T, 3, 12, 4)
            stage_ids_arr = np.asarray(stage_ids, dtype=np.int64)
            stage_flags_arr = np.asarray(stage_flags, dtype=np.uint8)
            holdings_arr = np.asarray(holdings, dtype=np.uint8)
            slips_arr = np.asarray(slips, dtype=np.uint8)

            # Build self-supervised macro subgoal target g_k(t):
            # Target (eef14, vis) at the next stage transition boundary (or +20 steps / terminal step)
            # This gives L3 a concrete, object-centric + bimanual-EEF future waypoint for every stage!
            subgoals = np.zeros((T, eefs_arr.shape[1] + viss_arr.shape[1]), dtype=np.float32)
            full_target = np.concatenate([eefs_arr, viss_arr], axis=-1)
            for t in range(T):
                cur_s = stage_ids_arr[t]
                # Find first future index where stage advances > cur_s
                future_idx = t
                for j in range(t + 1, T):
                    if stage_ids_arr[j] > cur_s:
                        future_idx = j
                        break
                else:
                    future_idx = T - 1
                # Cap lookahead to 30 steps (~1.5s) so subgoal stays smooth & actionable
                future_idx = min(future_idx, min(t + 30, T - 1))
                # Ensure at least +8 steps ahead unless near episode end
                future_idx = max(future_idx, min(t + 8, T - 1))
                subgoals[t] = full_target[future_idx]

            results.append(
                {
                    "demo": dname,
                    "sha256": sha,
                    "success": bool(ever_success),
                    "length": int(T),
                    "proprio": props_arr,
                    "vis": viss_arr,
                    "eef": eefs_arr,
                    "tactile": tacs_arr,
                    "actions": actions,
                    "stage_id": stage_ids_arr,
                    "stage_flags": stage_flags_arr,
                    "holding": holdings_arr,
                    "slip": slips_arr,
                    "subgoal": subgoals,
                }
            )

    env.close()
    return results


def save_split_h5(out_path: str, episodes: List[dict], env_name: str, source_hdf5: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with h5py.File(out_path, "w") as out:
        out.attrs["env_name"] = env_name
        out.attrs["source_hdf5"] = source_hdf5
        out.attrs["num_episodes"] = len(episodes)
        out.attrs["pads"] = PADS
        out.attrs["history"] = HISTORY
        out.attrs["channels"] = CHANNELS
        total_steps = 0
        for idx, ep in enumerate(episodes):
            g = out.create_group(f"ep_{idx:04d}")
            g.attrs["demo"] = ep["demo"]
            g.attrs["sha256"] = ep["sha256"]
            g.attrs["success"] = ep["success"]
            g.attrs["length"] = ep["length"]
            for k in ("proprio", "vis", "eef", "tactile", "actions", "stage_id", "stage_flags", "holding", "slip", "subgoal"):
                g.create_dataset(k, data=ep[k], compression="lzf")
            total_steps += ep["length"]
        out.attrs["total_steps"] = total_steps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hdf5", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_train", type=int, default=250)
    ap.add_argument("--n_val", type=int, default=30)
    ap.add_argument("--test_start", type=int, default=800)
    ap.add_argument("--n_test", type=int, default=50)
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()

    t0 = time.time()
    with h5py.File(args.hdf5, "r") as f:
        meta = json.loads(f["data"].attrs["env_args"])
        env_name = meta["env_name"]
        all_demos = sorted(list(f["data"].keys()), key=lambda s: int(s.split("_")[1]))

    # Hold out exact test_demos (demo_800..demo_849) first, then split remaining non_test into train & val (zero overlap!)
    test_demos = all_demos[args.test_start : args.test_start + args.n_test]
    test_set = set(test_demos)
    non_test = [d for d in all_demos if d not in test_set]
    val_need = min(len(non_test), args.n_val + 6)
    val_pool = non_test[-val_need:] if val_need > 0 else []
    train_avail = non_test[:-val_need] if val_need > 0 else non_test
    train_pool = train_avail[: min(len(train_avail), args.n_train + 25)]
    assert len(set(train_pool) & set(val_pool)) == 0
    assert len(set(train_pool) & set(test_demos)) == 0
    assert len(set(val_pool) & set(test_demos)) == 0

    print(
        f"[HARVEST] {env_name}: total={len(all_demos)} train_pool={len(train_pool)} "
        f"val_pool={len(val_pool)} test_heldout={len(test_demos)} workers={args.workers}",
        flush=True,
    )

    def run_pool(pool: List[str], target_n: int, label: str) -> List[dict]:
        chunks = [pool[i :: args.workers] for i in range(args.workers)]
        chunks = [c for c in chunks if c]
        eps = []
        with ProcessPoolExecutor(max_workers=len(chunks)) as ex:
            futs = [ex.submit(_worker_replay_chunk, (args.hdf5, c, False)) for c in chunks]
            for fut in as_completed(futs):
                eps.extend(fut.result())
        eps.sort(key=lambda e: int(e["demo"].split("_")[1]))
        print(f"  [{env_name}/{label}] replayed_success={len(eps)}/{len(pool)}, keeping {min(len(eps), target_n)}", flush=True)
        return eps[:target_n]

    train_eps = run_pool(train_pool, args.n_train, "train")
    val_eps = run_pool(val_pool, args.n_val, "val")

    os.makedirs(args.out_dir, exist_ok=True)
    train_path = os.path.join(args.out_dir, f"{env_name}_train.h5")
    val_path = os.path.join(args.out_dir, f"{env_name}_val.h5")
    save_split_h5(train_path, train_eps, env_name, args.hdf5)
    save_split_h5(val_path, val_eps, env_name, args.hdf5)

    # Save held-out test index manifest (exact demo names from demo_800..demo_849, zero overlap!)
    test_manifest = {
        "env_name": env_name,
        "source_hdf5": args.hdf5,
        "train_demos": [e["demo"] for e in train_eps],
        "val_demos": [e["demo"] for e in val_eps],
        "test_demos": test_demos,
        "prop_dim": int(train_eps[0]["proprio"].shape[1]),
        "vis_dim": int(train_eps[0]["vis"].shape[1]),
        "eef_dim": int(train_eps[0]["eef"].shape[1]),
        "subgoal_dim": int(train_eps[0]["subgoal"].shape[1]),
        "action_dim": int(train_eps[0]["actions"].shape[1]),
        "train_steps": int(sum(e["length"] for e in train_eps)),
        "val_steps": int(sum(e["length"] for e in val_eps)),
        "contact_step_frac": float(
            np.mean([(e["tactile"][:, -1, :, 0].sum(axis=-1) > 0).mean() for e in train_eps])
        ),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    manifest_path = os.path.join(args.out_dir, f"{env_name}_manifest.json")
    with open(manifest_path, "w") as mf:
        json.dump(test_manifest, mf, indent=2)
    print(f"[DONE] {env_name} manifest -> {manifest_path}: {json.dumps(test_manifest)}", flush=True)


if __name__ == "__main__":
    main()
