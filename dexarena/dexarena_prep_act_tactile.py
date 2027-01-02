"""Prepare official DexArena 256x256 ACT dataset + calibrated 12-pad PhysX-5 tactile arrays.

Runs DexArena's exact official pipeline:
  1. data_gen.render_pixel_demos (--camera-preset cabinet_fixed --image-size 256)
  2. train/prepare_image_dataset.py (--history-offsets 0 2 4)
  3. Replays the 100 recorded demos in CPU PhysX-5 using DexArenaTactileSensor(..., use_control_dt=True)
     (impulse / control_dt = 0.05s -> calibrated forces in ~3-30 N inside F_MAX=50 N)
     and writes tactile.npy (N, 3, 12, 4), stage_id.npy (N,), holding.npy (N,), slip.npy (N,)
     aligned 1-to-1 with episodes.csv in the ACT dataset directory.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
import pickle
import subprocess
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

DEXARENA_ROOT = os.environ.get("DEXARENA_ROOT", str(Path(__file__).resolve().parents[2] / "DexArena"))
if DEXARENA_ROOT not in sys.path:
    sys.path.insert(0, DEXARENA_ROOT)

from dexarena_tactile import _make_cpu_physics_env
from dexarena_tactile import DexArenaTactileSensor, compute_dexarena_stage_ids

OFFICIAL_HORIZONS = {
    "CabinetPouringOpenCabinet-Sharpa-v1": 600,
    "CabinetPouringPickBottle-Sharpa-v1": 900,
    "CabinetPouringPourBeads-Sharpa-v1": 700,
    "CabinetPouringUnscrewCap-Sharpa-v1": 1400,
    "DrawerPlugOpenDrawer-Sharpa-v1": 600,
    "DrawerPlugInsertPlug-Sharpa-v1": 900,
    "DrawerPlugPickCharger-Sharpa-v1": 900,
    "MealPreparationOpenLunchBox-Sharpa-v1": 300,
    "MealPreparationPlaceBread-Sharpa-v1": 400,
    "NutBoltPickBolt-Sharpa-v1": 700,
    "NutBoltSeatNut-Sharpa-v1": 800,
    "NutBoltTurnNut-Sharpa-v1": 900,
    "PackageOpeningOpenPackage-Sharpa-v1": 500,
    "PackageOpeningExtractApple-Sharpa-v1": 700,
}


def _harvest_shard(args) -> List[Tuple[int, Dict[str, Any]]]:
    task_dir, ep_entries, trim_start, env_id, robot_uids = args
    import torch
    from data_gen.recordings import replay_recording as RR
    from data_gen.recordings.episode_store import restore_seed
    from data_gen.recordings.replay_compare_video import _warm_up_from_frame0
    from data_gen.replay.verify_recording_fidelity import robot_key_of

    torch.set_num_threads(1)
    env = None
    out = []
    for ep_i, entry in ep_entries:
        shash = entry["source_hash"]
        ep_dir = Path(task_dir) / "replay" / f"source_{shash}"
        meta = json.loads((ep_dir / "meta.json").read_text())
        raw_states = pickle.loads((ep_dir / "raw_states.pkl").read_bytes())
        z = np.load(ep_dir / "episode.npz")
        actions = np.asarray(z["actions"], dtype=np.float32)
        succs = np.asarray(z["success"]).reshape(-1).astype(np.float32)
        idn = meta["identity_manifest"]
        if env is not None:
            env.close()
        env = _make_cpu_physics_env(idn)
        env.reset(seed=restore_seed(meta))
        rkey = robot_key_of(env.unwrapped, raw_states[0])
        RR._set_raw_state(env, raw_states[0])
        _warm_up_from_frame0(env, raw_states[0], rkey, hold_steps=1)
        sensor = DexArenaTactileSensor(env, use_control_dt=True)
        sensor.reset()

        T = len(actions)
        tacs = np.zeros((T, 3, 12, 4), dtype=np.float32)
        holds = np.zeros((T,), dtype=np.float32)
        slips = np.zeros((T,), dtype=np.float32)
        fns = []
        for t in range(T):
            th, info_t = sensor.step()
            tacs[t] = th
            holds[t] = float(info_t["holding"])
            slips[t] = float(info_t["slip"])
            if info_t["total_fn"] > 1e-3:
                fns.append(float(info_t["total_fn"]))
            env.step(torch.from_numpy(actions[t : t + 1]))

        s0 = min(trim_start, max(0, T - 1))
        tac_trim = tacs[s0:]
        hold_trim = holds[s0:]
        slip_trim = slips[s0:]
        succ_trim = succs[s0:]
        stage_trim = compute_dexarena_stage_ids(hold_trim, succ_trim)
        out.append(
            (
                ep_i,
                {
                    "tactile": tac_trim,
                    "holding": hold_trim,
                    "slip": slip_trim,
                    "stage_id": stage_trim,
                    "med_fn": float(np.median(fns)) if fns else 0.0,
                    "active_frac": float(np.mean(np.any(tac_trim[:, -1, :, 0] > 0.5, axis=-1))),
                },
            )
        )
    if env is not None:
        env.close()
    return out


def align_len(arr: np.ndarray, L: int) -> np.ndarray:
    if len(arr) == L:
        return arr
    if len(arr) > L:
        return arr[:L]
    pad = np.repeat(arr[-1:], L - len(arr), axis=0)
    return np.concatenate([arr, pad], axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--env_id", required=True)
    ap.add_argument("--demo_root", default=os.path.join(DEXARENA_ROOT, "data", "sharpa"))
    ap.add_argument("--out_root", default="./act_datasets_256")
    ap.add_argument("--image_size", type=int, default=256)
    ap.add_argument("--camera_preset", default="cabinet_fixed")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--keep_pixels_h5", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    task_dir = (Path(args.demo_root) / args.env_id).resolve()
    info = json.loads((task_dir / "meta" / "info.json").read_text())
    sm = json.loads((task_dir / "meta" / "subset_manifest.json").read_text())
    robot_uids = str(info["robot_type"])
    horizon = OFFICIAL_HORIZONS.get(args.env_id, 600)
    trim_start = int(sm.get("trim_start_frames", 0))

    out_dir = (Path(args.out_root) / args.env_id).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    pixels_h5 = out_dir / f"pixels_{args.image_size}.h5"
    act_dir = out_dir / "act_data"

    # Step 1: Official pixel rendering at 256x256 with cabinet_fixed
    if not (act_dir / "dataset_info.json").exists():
        if not pixels_h5.exists():
            cmd1 = [
                sys.executable, "-m", "data_gen.render_pixel_demos",
                "--demo-path", str(task_dir),
                "--env-id", args.env_id,
                "--robot-uids", robot_uids,
                "--control-mode", "pd_joint_pos",
                "--camera-preset", args.camera_preset,
                "--image-size", str(args.image_size),
                "--max-episode-steps", str(horizon),
                "--out", str(pixels_h5),
            ]
            print("[PREP-ACT] Step 1 render_pixel_demos:", " ".join(cmd1), flush=True)
            subprocess.run(cmd1, cwd=DEXARENA_ROOT, check=True)

        # Step 2: Official prepare_image_dataset.py (--history-offsets 0 2 4)
        cmd2 = [
            sys.executable, f"{DEXARENA_ROOT}/train/prepare_image_dataset.py",
            "--pixels", str(pixels_h5),
            "--out", str(act_dir),
            "--history-offsets", "0", "2", "4",
            "--overwrite",
        ]
        print("[PREP-ACT] Step 2 prepare_image_dataset:", " ".join(cmd2), flush=True)
        subprocess.run(cmd2, cwd=DEXARENA_ROOT, check=True)

        if not args.keep_pixels_h5 and pixels_h5.exists():
            pixels_h5.unlink()

    # Step 3: Harvest calibrated 12-pad PhysX-5 tactile (control_dt = 0.05s) aligned to episodes.csv
    tac_path = act_dir / "tactile.npy"
    if not tac_path.exists():
        eps_df = pd.read_csv(act_dir / "episodes.csv")
        N = int(eps_df["end_exclusive"].max())
        chosen = list(enumerate(sm["chosen"]))
        n_workers = max(1, min(args.workers, len(chosen)))
        shards = [chosen[i::n_workers] for i in range(n_workers)]
        print(
            f"[PREP-ACT] Step 3 calibrated PhysX-5 tactile harvest: "
            f"{args.env_id} eps={len(chosen)} N={N} workers={n_workers} (control_dt=0.05s)",
            flush=True,
        )
        all_rec: Dict[int, Dict[str, Any]] = {}
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futs = [
                ex.submit(_harvest_shard, (str(task_dir), sh, trim_start, args.env_id, robot_uids))
                for sh in shards if sh
            ]
            for fut in futs:
                for ep_i, rec in fut.result():
                    all_rec[ep_i] = rec

        tac_arr = np.zeros((N, 3, 12, 4), dtype=np.float32)
        stage_arr = np.zeros((N,), dtype=np.int64)
        hold_arr = np.zeros((N,), dtype=np.float32)
        slip_arr = np.zeros((N,), dtype=np.float32)
        med_fns = []
        act_fracs = []

        for _, row in eps_df.iterrows():
            ep_i = int(row["episode_index"])
            s, e = int(row["start"]), int(row["end_exclusive"])
            L = e - s
            rec = all_rec[ep_i]
            tac_arr[s:e] = align_len(rec["tactile"], L)
            stage_arr[s:e] = align_len(rec["stage_id"], L)
            hold_arr[s:e] = align_len(rec["holding"], L)
            slip_arr[s:e] = align_len(rec["slip"], L)
            if rec["med_fn"] > 0:
                med_fns.append(rec["med_fn"])
            act_fracs.append(rec["active_frac"])

        np.save(act_dir / "tactile.npy", tac_arr)
        np.save(act_dir / "stage_id.npy", stage_arr)
        np.save(act_dir / "holding.npy", hold_arr)
        np.save(act_dir / "slip.npy", slip_arr)

        tac_meta = {
            "use_control_dt": True,
            "control_dt_sec": 0.05,
            "f_max_n": 50.0,
            "n_frames": N,
            "n_episodes": len(eps_df),
            "median_fn_n": float(np.median(med_fns)) if med_fns else 0.0,
            "mean_active_frac": float(np.mean(act_fracs)) if act_fracs else 0.0,
            "mean_hold_frac": float(np.mean(hold_arr > 0.5)),
            "mean_slip_frac": float(np.mean(slip_arr > 0.5)),
        }
        (act_dir / "tactile_meta.json").write_text(json.dumps(tac_meta, indent=2))
        print(
            f"[PREP-ACT DONE] {args.env_id} ({time.time()-t0:.1f}s) | "
            f"med_Fn={tac_meta['median_fn_n']:.2f}N active={tac_meta['mean_active_frac']*100:.1f}% "
            f"hold={tac_meta['mean_hold_frac']*100:.1f}% slip={tac_meta['mean_slip_frac']*100:.1f}%",
            flush=True,
        )
    else:
        print(f"[PREP-ACT SKIP] {act_dir} already complete.", flush=True)


if __name__ == "__main__":
    main()
