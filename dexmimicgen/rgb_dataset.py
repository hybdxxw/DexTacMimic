"""Zero-copy aligned RGB + tactile dataset loader for official-route DexMimicGen training.

Reads camera names dynamically from source HDF5 env_args, aligns uint8 RGB frames 1:1 with
harvested_full/{ENV}_{train,val}.h5 by exact demo name, and stores frames in contiguous RAM
(<= 22 GB) or auto-cleaned /tmp memmap (> 22 GB) for < 1 ms window slicing.
"""

from __future__ import annotations

import atexit
import json
import os
import tempfile
from typing import Dict, List, Tuple

import h5py
import numpy as np
import torch


def _attr_str_list(hf: h5py.File, key: str) -> List[str]:
    if key not in hf.attrs:
        return []
    raw = hf.attrs[key]
    if isinstance(raw, (bytes, str)):
        text = raw.decode() if isinstance(raw, bytes) else raw
        try:
            val = json.loads(text)
            if isinstance(val, list):
                return [str(x) for x in val]
        except json.JSONDecodeError:
            return [p for p in text.split(",") if p]
    return [str(x) for x in list(raw)]


def load_rgb_dataset(
    harvest_h5: str,
    source_hdf5: str = "",
    split_tag: str = "train",
    ram_limit_gb: float = 22.0,
) -> dict:
    with h5py.File(harvest_h5, "r") as hf:
        ep_keys = sorted(list(hf.keys()))
        if not ep_keys:
            raise RuntimeError(f"empty harvest h5: {harvest_h5}")
        embedded = "images" in hf[ep_keys[0]]
        lengths: List[int] = []
        demos: List[str] = []
        props, eefs, tacs, acts, stages, holds, slips = [], [], [], [], [], [], []
        for k in ep_keys:
            g = hf[k]
            demos.append(str(g.attrs["demo"]))
            L = int(g.attrs["length"])
            lengths.append(L)
            props.append(g["proprio"][:].astype(np.float32))
            eefs.append(g["eef"][:].astype(np.float32))
            tacs.append(g["tactile"][:].astype(np.float32))
            acts.append(g["actions"][:].astype(np.float32))
            stages.append(g["stage_id"][:].astype(np.int64))
            holds.append(g["holding"][:].astype(np.float32))
            slips.append(g["slip"][:].astype(np.float32))
        env_name = str(hf.attrs.get("env_name", "unknown"))
        if embedded:
            first_img = hf[ep_keys[0]]["images"]
            if first_img.ndim != 5:
                raise RuntimeError(f"{harvest_h5}: images must be (T,V,H,W,C), got {first_img.shape}")
            v, h, w, c = (int(first_img.shape[1]), int(first_img.shape[2]), int(first_img.shape[3]), int(first_img.shape[4]))
            cam_names = _attr_str_list(hf, "cam_names") or [f"view{i}" for i in range(v)]
            cam_keys = _attr_str_list(hf, "cam_keys") or list(cam_names)
        else:
            if not source_hdf5:
                raise RuntimeError(f"{harvest_h5} has no images dataset and source_hdf5 is empty")
            cam_names = []
            cam_keys = []
            v = h = w = c = 0

    if not embedded:
        ram_limit_gb = float(os.environ.get("RGB_RAM_LIMIT_GB", ram_limit_gb))
        with h5py.File(source_hdf5, "r") as sf:
            env_args = json.loads(sf["data"].attrs["env_args"])
            env_name = str(env_args.get("env_name", env_name))
            cam_names = list(env_args["env_kwargs"]["camera_names"])
            cam_keys = [f"{c}_image" for c in cam_names]
            first_img = sf["data"][demos[0]]["obs"][cam_keys[0]]
            h, w, c = int(first_img.shape[1]), int(first_img.shape[2]), int(first_img.shape[3])
            v = len(cam_keys)

    total_steps = sum(lengths)
    est_bytes = total_steps * v * h * w * c
    est_gb = est_bytes / (1024.0 ** 3)
    ram_limit_gb = float(os.environ.get("RGB_RAM_LIMIT_GB", ram_limit_gb))

    mmap_path = None
    if est_gb > ram_limit_gb:
        tmp_dir = os.environ.get("SLURM_TMPDIR") or "/tmp"
        fd, mmap_path = tempfile.mkstemp(prefix=f"rgb_{env_name}_{split_tag}_", suffix=".bin", dir=tmp_dir)
        os.close(fd)
        imgs_buf = np.memmap(mmap_path, dtype=np.uint8, mode="w+", shape=(total_steps, v, h, w, c))

        def _cleanup(p=mmap_path):
            try:
                if os.path.exists(p):
                    os.remove(p)
            except OSError:
                pass

        atexit.register(_cleanup)
        storage_mode = f"memmap:{mmap_path}"
    else:
        imgs_buf = np.empty((total_steps, v, h, w, c), dtype=np.uint8)
        storage_mode = "ram"

    offsets = np.zeros(len(demos), dtype=np.int64)
    cur = 0
    if embedded:
        with h5py.File(harvest_h5, "r") as hf:
            for i, (k, L) in enumerate(zip(ep_keys, lengths)):
                offsets[i] = cur
                arr = hf[k]["images"][:]
                assert arr.shape[0] >= L, f"RGB length mismatch for {k}: {arr.shape[0]} < {L}"
                imgs_buf[cur : cur + L] = arr[:L]
                cur += L
    else:
        with h5py.File(source_hdf5, "r") as sf:
            for i, (dn, L) in enumerate(zip(demos, lengths)):
                offsets[i] = cur
                obs_g = sf["data"][dn]["obs"]
                for vi, ck in enumerate(cam_keys):
                    arr = obs_g[ck][:]
                    assert arr.shape[0] >= L, f"RGB length mismatch for {dn}/{ck}: {arr.shape[0]} < {L}"
                    imgs_buf[cur : cur + L, vi] = arr[:L]
                cur += L

    if mmap_path is not None:
        imgs_buf.flush()

    episodes = []
    for i in range(len(demos)):
        L = lengths[i]
        # Compute future target step index (same stage-transition + [8, 30] lookahead as harvest_data.py)
        sid = stages[i]
        fut_idx = np.zeros(L, dtype=np.int64)
        for t in range(L):
            cs = sid[t]
            j_found = L - 1
            for j in range(t + 1, L):
                if sid[j] > cs:
                    j_found = j
                    break
            j_found = min(j_found, min(t + 30, L - 1))
            j_found = max(j_found, min(t + 8, L - 1))
            fut_idx[t] = j_found

        episodes.append(
            {
                "demo": demos[i],
                "offset": int(offsets[i]),
                "length": L,
                "proprio": props[i],
                "eef": eefs[i],
                "tactile": tacs[i],
                "actions": acts[i],
                "stage_id": sid,
                "holding": holds[i],
                "slip": slips[i],
                "future_idx": fut_idx,
            }
        )

    print(
        f"[RGB-DATA] {env_name}/{split_tag}: eps={len(episodes)} steps={total_steps} "
        f"views={v} {cam_names} img={h}x{w}x{c} ({est_gb:.2f} GB, {storage_mode})",
        flush=True,
    )
    return {
        "env_name": env_name,
        "cam_names": cam_names,
        "cam_keys": cam_keys,
        "num_views": v,
        "img_hwc": (h, w, c),
        "imgs": imgs_buf,
        "episodes": episodes,
        "prop_dim": int(props[0].shape[1]),
        "eef_dim": int(eefs[0].shape[1]),
        "act_dim": int(acts[0].shape[1]),
        "total_steps": total_steps,
    }


def compute_rgb_stats(ds: dict) -> Dict[str, Tuple[torch.Tensor, torch.Tensor]]:
    stats = {}
    for k in ("proprio", "eef", "actions"):
        arr = np.concatenate([ep[k] for ep in ds["episodes"]], axis=0)
        mean = torch.from_numpy(arr.mean(axis=0).astype(np.float32))
        std = torch.from_numpy(arr.std(axis=0).astype(np.float32)).clamp_min(1e-3)
        stats[k] = (mean, std)
    return stats


def sample_rgb_window_batch(
    ds: dict,
    batch_size: int = 24,
    win_len: int = 8,
    chunk_len: int = 16,
    rng: np.random.Generator = None,
    p_occ: float = 0.0,
    augment_tactile: bool = True,
    p_tac_drop: float = 0.10,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, torch.Tensor]:
    if rng is None:
        rng = np.random.default_rng()
    eps = ds["episodes"]
    imgs_buf = ds["imgs"]
    v, h, w, c = ds["num_views"], *ds["img_hwc"]
    prop_dim = ds["prop_dim"]
    eef_dim = ds["eef_dim"]
    act_dim = ds["act_dim"]

    imgs_w = np.empty((batch_size, win_len, v, h, w, c), dtype=np.uint8)
    imgs_clean_last = np.empty((batch_size, 1, v, h, w, c), dtype=np.uint8)
    imgs_next = np.empty((batch_size, 1, v, h, w, c), dtype=np.uint8)
    imgs_future = np.empty((batch_size, 1, v, h, w, c), dtype=np.uint8)

    prop_w = np.zeros((batch_size, win_len, prop_dim), dtype=np.float32)
    vis_valid_w = np.ones((batch_size, win_len, 1), dtype=np.float32)
    occ_age_w = np.zeros((batch_size, win_len, 1), dtype=np.float32)
    tac_w = np.zeros((batch_size, win_len, 3, 12, 4), dtype=np.float32)

    prop_next = np.zeros((batch_size, prop_dim), dtype=np.float32)
    tac_next = np.zeros((batch_size, 12, 4), dtype=np.float32)
    future_eef = np.zeros((batch_size, eef_dim), dtype=np.float32)
    act_chunk = np.zeros((batch_size, chunk_len, act_dim), dtype=np.float32)
    stage = np.zeros((batch_size,), dtype=np.int64)
    hold = np.zeros((batch_size, 1), dtype=np.float32)
    slip = np.zeros((batch_size, 1), dtype=np.float32)

    w_off = np.arange(-win_len + 1, 1)
    c_off = np.arange(chunk_len)
    ep_idxs = rng.integers(0, len(eps), size=batch_size)

    for b, ei in enumerate(ep_idxs):
        ep = eps[int(ei)]
        L = ep["length"]
        off = ep["offset"]
        t = int(rng.integers(0, L))
        wi = np.clip(t + w_off, 0, L - 1)
        t_next = min(t + 1, L - 1)
        t_fut = int(ep["future_idx"][t])

        iw = imgs_buf[off + wi]
        imgs_clean_last[b, 0] = imgs_buf[off + t]
        imgs_next[b, 0] = imgs_buf[off + t_next]
        imgs_future[b, 0] = imgs_buf[off + t_fut]

        vv = np.ones((win_len, 1), dtype=np.float32)
        oa = np.zeros((win_len, 1), dtype=np.float32)
        if p_occ > 0.0 and rng.random() < p_occ:
            # Contiguous pixel blackout on tail of window (real camera drop simulation)
            k_occ = int(rng.integers(1, win_len + 1))
            start = win_len - k_occ
            anchor = iw[max(0, start - 1)].copy()
            iw = iw.copy()
            iw[start:] = anchor
            vv[start:, 0] = 0.0
            base_age = float(rng.integers(0, 40)) if start == 0 else 0.0
            oa[start:, 0] = np.minimum((base_age + np.arange(1, k_occ + 1, dtype=np.float32)) / 50.0, 1.5)

        imgs_w[b] = iw
        vis_valid_w[b] = vv
        occ_age_w[b] = oa
        prop_w[b] = ep["proprio"][wi]

        tw = ep["tactile"][wi].copy()
        if augment_tactile:
            is_occ = bool(vv.min() < 0.5)
            # Never drop tactile when vision is occluded; force tactile reliance during blackout!
            if (not is_occ) and p_tac_drop > 0.0 and rng.random() < p_tac_drop:
                tw.fill(0.0)
            else:
                fn_scale = rng.uniform(0.75, 1.25, size=(1, 1, 12, 1)).astype(np.float32)
                fric_scale = rng.uniform(0.45, 1.20, size=(1, 1, 12, 2)).astype(np.float32)
                scale = np.concatenate([fn_scale, fric_scale], axis=-1)
                noise = rng.normal(0.0, 0.025, size=tw[..., 1:].shape).astype(np.float32)
                tw[..., 1:] = np.clip(tw[..., 1:] * scale + noise, 0.0, 1.0)
                tw[..., 1:] *= (tw[..., :1] > 0.5).astype(np.float32)
                pad_keep = (rng.random((1, 1, 12, 1)) > 0.10).astype(np.float32)
                tw *= pad_keep
        tac_w[b] = tw

        prop_next[b] = ep["proprio"][t_next]
        tac_next[b] = ep["tactile"][t_next, -1]
        future_eef[b] = ep["eef"][t_fut]
        ci = np.minimum(t + c_off, L - 1)
        act_chunk[b] = ep["actions"][ci]
        stage[b] = ep["stage_id"][t]
        hold[b, 0] = ep["holding"][t]
        slip[b, 0] = ep["slip"][t]

    return {
        "imgs_w": torch.from_numpy(imgs_w).to(device, non_blocking=True),
        "imgs_clean_last": torch.from_numpy(imgs_clean_last).to(device, non_blocking=True),
        "imgs_next": torch.from_numpy(imgs_next).to(device, non_blocking=True),
        "imgs_future": torch.from_numpy(imgs_future).to(device, non_blocking=True),
        "prop_w": torch.from_numpy(prop_w).to(device, non_blocking=True),
        "vis_valid_w": torch.from_numpy(vis_valid_w).to(device, non_blocking=True),
        "occ_age_w": torch.from_numpy(occ_age_w).to(device, non_blocking=True),
        "tac_w": torch.from_numpy(tac_w).to(device, non_blocking=True),
        "prop_next": torch.from_numpy(prop_next).to(device, non_blocking=True),
        "tac_next": torch.from_numpy(tac_next).to(device, non_blocking=True),
        "future_eef": torch.from_numpy(future_eef).to(device, non_blocking=True),
        "act_chunk": torch.from_numpy(act_chunk).to(device, non_blocking=True),
        "stage": torch.from_numpy(stage).to(device, non_blocking=True),
        "hold": torch.from_numpy(hold).to(device, non_blocking=True),
        "slip": torch.from_numpy(slip).to(device, non_blocking=True),
    }


def sample_rgb_seq_batch(
    ds: dict,
    batch_size: int = 16,
    seq_len: int = 10,
    rng: np.random.Generator = None,
    p_occ: float = 0.0,
    augment_tactile: bool = True,
    p_tac_drop: float = 0.10,
    include_pyramid_targets: bool = False,
    device: torch.device = torch.device("cpu"),
) -> Dict[str, torch.Tensor]:
    if rng is None:
        rng = np.random.default_rng()
    eps = ds["episodes"]
    imgs_buf = ds["imgs"]
    v, h, w, c = ds["num_views"], *ds["img_hwc"]
    prop_dim = ds["prop_dim"]
    eef_dim = ds["eef_dim"]
    act_dim = ds["act_dim"]

    imgs_seq = np.empty((batch_size, seq_len, v, h, w, c), dtype=np.uint8)
    prop_seq = np.zeros((batch_size, seq_len, prop_dim), dtype=np.float32)
    act_seq = np.zeros((batch_size, seq_len, act_dim), dtype=np.float32)

    if include_pyramid_targets:
        imgs_next_last = np.empty((batch_size, 1, v, h, w, c), dtype=np.uint8)
        imgs_fut_last = np.empty((batch_size, 1, v, h, w, c), dtype=np.uint8)
        imgs_clean_seq = np.empty((batch_size, seq_len, v, h, w, c), dtype=np.uint8) if p_occ > 0.0 else None
        prop_next_seq = np.zeros((batch_size, seq_len, prop_dim), dtype=np.float32)
        vis_valid_seq = np.ones((batch_size, seq_len, 1), dtype=np.float32)
        occ_age_seq = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
        tac_seq = np.zeros((batch_size, seq_len, 3, 12, 4), dtype=np.float32)
        tac_next_seq = np.zeros((batch_size, seq_len, 12, 4), dtype=np.float32)
        stage_seq = np.zeros((batch_size, seq_len), dtype=np.int64)
        hold_seq = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
        slip_seq = np.zeros((batch_size, seq_len, 1), dtype=np.float32)
        future_eef_seq = np.zeros((batch_size, seq_len, eef_dim), dtype=np.float32)

    s_off = np.arange(seq_len)
    ep_idxs = rng.integers(0, len(eps), size=batch_size)
    for b, ei in enumerate(ep_idxs):
        ep = eps[int(ei)]
        L = ep["length"]
        off = ep["offset"]
        t0 = int(rng.integers(0, max(1, L - seq_len + 1))) if L >= seq_len else 0
        si = np.minimum(t0 + s_off, L - 1)
        im_s = imgs_buf[off + si]
        prop_seq[b] = ep["proprio"][si]
        act_seq[b] = ep["actions"][si]

        if not include_pyramid_targets:
            if p_occ > 0.0 and rng.random() < p_occ:
                k_occ = int(rng.integers(1, seq_len + 1))
                start = seq_len - k_occ
                anchor = im_s[max(0, start - 1)].copy()
                im_s = im_s.copy()
                im_s[start:] = anchor
            imgs_seq[b] = im_s
            continue

        si_next = np.minimum(si + 1, L - 1)
        t_fut_last = int(ep["future_idx"][si[-1]])
        fut_idxs = ep["future_idx"][si]

        if imgs_clean_seq is not None:
            imgs_clean_seq[b] = im_s

        vv = np.ones((seq_len, 1), dtype=np.float32)
        oa = np.zeros((seq_len, 1), dtype=np.float32)
        if p_occ > 0.0 and rng.random() < p_occ:
            k_occ = int(rng.integers(1, seq_len + 1))
            start = seq_len - k_occ
            anchor = im_s[max(0, start - 1)].copy()
            im_s = im_s.copy()
            im_s[start:] = anchor
            vv[start:, 0] = 0.0
            base_age = float(rng.integers(0, 40)) if start == 0 else 0.0
            oa[start:, 0] = np.minimum((base_age + np.arange(1, k_occ + 1, dtype=np.float32)) / 50.0, 1.5)

        imgs_seq[b] = im_s
        imgs_next_last[b, 0] = imgs_buf[off + si_next[-1]]
        imgs_fut_last[b, 0] = imgs_buf[off + t_fut_last]
        vis_valid_seq[b] = vv
        occ_age_seq[b] = oa
        prop_next_seq[b] = ep["proprio"][si_next]

        ts = ep["tactile"][si].copy()
        if augment_tactile:
            is_occ = bool(vv.min() < 0.5)
            # Never drop tactile when vision is occluded; cover 0.45x-1.20x friction/shear shift!
            if (not is_occ) and p_tac_drop > 0.0 and rng.random() < p_tac_drop:
                ts.fill(0.0)
            else:
                fn_scale = rng.uniform(0.75, 1.25, size=(1, 1, 12, 1)).astype(np.float32)
                fric_scale = rng.uniform(0.45, 1.20, size=(1, 1, 12, 2)).astype(np.float32)
                scale = np.concatenate([fn_scale, fric_scale], axis=-1)
                noise = rng.normal(0.0, 0.025, size=ts[..., 1:].shape).astype(np.float32)
                ts[..., 1:] = np.clip(ts[..., 1:] * scale + noise, 0.0, 1.0)
                ts[..., 1:] *= (ts[..., :1] > 0.5).astype(np.float32)
                pad_keep = (rng.random((1, 1, 12, 1)) > 0.10).astype(np.float32)
                ts *= pad_keep
        tac_seq[b] = ts
        tac_next_seq[b] = ep["tactile"][si_next, -1]
        stage_seq[b] = ep["stage_id"][si]
        hold_seq[b, :, 0] = ep["holding"][si]
        slip_seq[b, :, 0] = ep["slip"][si]
        future_eef_seq[b] = ep["eef"][fut_idxs]

    out = {
        "imgs_seq": torch.from_numpy(imgs_seq).to(device, non_blocking=True),
        "prop_seq": torch.from_numpy(prop_seq).to(device, non_blocking=True),
        "act_seq": torch.from_numpy(act_seq).to(device, non_blocking=True),
    }
    if include_pyramid_targets:
        out.update(
            {
                "imgs_next_last": torch.from_numpy(imgs_next_last).to(device, non_blocking=True),
                "imgs_fut_last": torch.from_numpy(imgs_fut_last).to(device, non_blocking=True),
                "prop_next_seq": torch.from_numpy(prop_next_seq).to(device, non_blocking=True),
                "vis_valid_seq": torch.from_numpy(vis_valid_seq).to(device, non_blocking=True),
                "occ_age_seq": torch.from_numpy(occ_age_seq).to(device, non_blocking=True),
                "tac_seq": torch.from_numpy(tac_seq).to(device, non_blocking=True),
                "tac_next_seq": torch.from_numpy(tac_next_seq).to(device, non_blocking=True),
                "stage_seq": torch.from_numpy(stage_seq).to(device, non_blocking=True),
                "hold_seq": torch.from_numpy(hold_seq).to(device, non_blocking=True),
                "slip_seq": torch.from_numpy(slip_seq).to(device, non_blocking=True),
                "future_eef_seq": torch.from_numpy(future_eef_seq).to(device, non_blocking=True),
            }
        )
        if imgs_clean_seq is not None:
            out["imgs_clean_seq"] = torch.from_numpy(imgs_clean_seq).to(device, non_blocking=True)
    return out
