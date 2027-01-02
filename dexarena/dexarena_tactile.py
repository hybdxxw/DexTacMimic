"""Shared DexArena (ManiSkill3 / SAPIEN3) tactile sensor, camera rig, and eval utilities.

Maps Sharpa five-fingered hands (single-arm left/right or dual-arm) into the exact
12-pad visuotactile representation used across DexTacMimic:
  Pads 0..5  : Left  [palm, thumb, index, middle, ring, pinky]
  Pads 6..11 : Right [palm, thumb, index, middle, ring, pinky]
  Channels 4 : [contact_flag, log_normal_force, log_tangential_force, damped_shear_ratio]
  History  3 : rolling 3-step window -> (3, 12, 4) float32
"""

from __future__ import annotations

import copy
import json
import math
import os
import sys
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

DEXARENA_ROOT = os.environ.get("DEXARENA_ROOT", str(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "DexArena"))))
if DEXARENA_ROOT not in sys.path:
    sys.path.insert(0, DEXARENA_ROOT)

PADS = 12
CHANNELS = 4
HISTORY = 3
F_MAX = 50.0
EPS_SHEAR = 0.5
IMG_SIZE = 84

ZONE_NAMES = [
    "left_palm", "left_thumb", "left_index", "left_middle", "left_ring", "left_pinky",
    "right_palm", "right_thumb", "right_index", "right_middle", "right_ring", "right_pinky",
]


def classify_sharpa_link_to_pad(link_name: str) -> Optional[int]:
    """Map a Sharpa URDF link name to pad index 0..11, or None if not a hand link."""
    n = link_name.lower()
    if n.startswith("left_"):
        base = 0
        rest = n[len("left_"):]
    elif n.startswith("right_"):
        base = 6
        rest = n[len("right_"):]
    else:
        return None

    if "thumb" in rest:
        return base + 1
    if "index" in rest:
        return base + 2
    if "middle" in rest:
        return base + 3
    if "ring" in rest:
        return base + 4
    if "pinky" in rest:
        return base + 5
    if "hand_c_mc" in rest or "palm" in rest or "hand_wrist" in rest or "hand_base" in rest:
        return base + 0
    return None


def _encode_pad_forces(fn: np.ndarray, ft: np.ndarray) -> np.ndarray:
    """Encode (12,) normal and tangential forces [N] into (12, 4) bounded channels."""
    out = np.zeros((PADS, CHANNELS), dtype=np.float32)
    active = fn > 1e-4
    if not np.any(active):
        return out
    log_denom = math.log(1.0 + F_MAX)
    out[active, 0] = 1.0
    out[active, 1] = np.log1p(np.minimum(fn[active], F_MAX)) / log_denom
    out[active, 2] = np.log1p(np.minimum(ft[active], F_MAX)) / log_denom
    out[active, 3] = np.minimum(ft[active] / (fn[active] + EPS_SHEAR), 2.0) / 2.0
    return out


class DexArenaTactileSensor:
    """Extracts 12-pad normal & tangential contact forces from SAPIEN3 / ManiSkill3 contacts."""

    def __init__(self, env, use_control_dt: bool = False):
        self.env = env
        self.base = env.unwrapped
        self.robot_link_names: set[str] = set()
        self.link_to_pad: Dict[str, int] = {}

        # Collect all robot link names across single or multi-agent robots
        agent = self.base.agent
        agents = list(getattr(agent, "agents", None) or [agent])
        for ag in agents:
            for lk in ag.robot.get_links():
                lname = str(lk.name)
                self.robot_link_names.add(lname)
                pad = classify_sharpa_link_to_pad(lname)
                if pad is not None:
                    self.link_to_pad[lname] = pad

        # Physics simulation timestep (impulse / sim_dt = force in Newtons)
        sim_dt = None
        try:
            sim_dt = float(self.base.scene.timestep)
        except Exception:
            pass
        if not sim_dt or sim_dt <= 0:
            try:
                sim_dt = 1.0 / float(getattr(self.base, "sim_freq", 100.0))
            except Exception:
                sim_dt = 0.01
        if use_control_dt:
            cf = float(getattr(self.base, "control_freq", 20.0) or 20.0)
            self.sim_dt = 1.0 / max(cf, 1.0)
        else:
            self.sim_dt = float(sim_dt)
        self.hist = np.zeros((HISTORY, PADS, CHANNELS), dtype=np.float32)
        self.prev_total_fn = 0.0

    def reset(self) -> np.ndarray:
        self.hist.fill(0.0)
        self.prev_total_fn = 0.0
        return self.hist.copy()

    def _get_raw_contacts(self):
        scene = self.base.scene
        if hasattr(scene, "sub_scenes") and len(scene.sub_scenes) > 0:
            sub = scene.sub_scenes[0]
            if hasattr(sub, "get_contacts"):
                return sub.get_contacts()
        if hasattr(scene, "get_contacts"):
            return scene.get_contacts()
        return []

    def read_forces(self) -> Tuple[np.ndarray, np.ndarray]:
        """Return (fn[12], ft[12]) in Newtons excluding intra-robot self-collisions."""
        fn = np.zeros((PADS,), dtype=np.float32)
        ft = np.zeros((PADS,), dtype=np.float32)
        inv_dt = 1.0 / max(self.sim_dt, 1e-6)

        contacts = self._get_raw_contacts()
        for c in contacts:
            bodies = getattr(c, "bodies", None)
            if not bodies or len(bodies) < 2:
                continue
            b0, b1 = bodies[0], bodies[1]
            n0 = str(getattr(getattr(b0, "entity", None), "name", "") or getattr(b0, "name", ""))
            n1 = str(getattr(getattr(b1, "entity", None), "name", "") or getattr(b1, "name", ""))

            r0 = n0 in self.robot_link_names
            r1 = n1 in self.robot_link_names
            # Skip robot self-collisions and non-robot contacts
            if (r0 and r1) or (not r0 and not r1):
                continue

            pad = self.link_to_pad.get(n0 if r0 else n1)
            if pad is None:
                continue

            pts = getattr(c, "points", None)
            if not pts:
                continue
            for pt in pts:
                imp = np.asarray(pt.impulse, dtype=np.float64).reshape(-1)
                if imp.size != 3:
                    continue
                fvec = imp * inv_dt
                fmag = float(np.linalg.norm(fvec))
                if fmag < 1e-6:
                    continue
                nvec = np.asarray(pt.normal, dtype=np.float64).reshape(-1)
                nlen = float(np.linalg.norm(nvec))
                if nlen > 1e-8:
                    nhat = nvec / nlen
                    fn_i = abs(float(np.dot(fvec, nhat)))
                    ft_vec = fvec - float(np.dot(fvec, nhat)) * nhat
                    ft_i = float(np.linalg.norm(ft_vec))
                else:
                    fn_i = fmag
                    ft_i = 0.0
                fn[pad] += fn_i
                ft[pad] += ft_i
        return fn, ft

    def step(self) -> Tuple[np.ndarray, Dict[str, float]]:
        """Read current step contacts, push to 3-step history, and return (hist, info)."""
        fn, ft = self.read_forces()
        frame = _encode_pad_forces(fn, ft)
        self.hist = np.concatenate([self.hist[1:], frame[None, :, :]], axis=0)

        active_pads = int(np.sum(frame[:, 0] > 0.5))
        total_fn = float(np.sum(fn))
        total_ft = float(np.sum(ft))
        max_shear = float(np.max(frame[:, 3])) if active_pads > 0 else 0.0
        holding = 1.0 if (active_pads >= 2 or total_fn > 0.5) else 0.0
        force_drop = (self.prev_total_fn > 1.0) and (total_fn < 0.6 * self.prev_total_fn)
        slip = 1.0 if (holding > 0.5 and (max_shear > 0.35 or force_drop)) else 0.0
        self.prev_total_fn = total_fn

        return self.hist.copy(), {
            "active_pads": active_pads,
            "total_fn": total_fn,
            "total_ft": total_ft,
            "max_shear": max_shear,
            "holding": holding,
            "slip": slip,
        }


def compute_dexarena_stage_ids(holding: np.ndarray, success: np.ndarray) -> np.ndarray:
    """Derive 4-stage task progression labels (0..3) from contact hold and success."""
    L = len(holding)
    stage = np.zeros((L,), dtype=np.int64)
    c_idx = np.flatnonzero(holding > 0.5)
    s_idx = np.flatnonzero(success > 0.5)
    first_c = int(c_idx[0]) if len(c_idx) > 0 else max(1, L // 4)
    first_s = int(s_idx[0]) if len(s_idx) > 0 else max(first_c + 1, int(0.85 * L))
    mid_c = first_c + max(1, (first_s - first_c) // 2)
    for t in range(L):
        if t >= first_s:
            stage[t] = 3
        elif t >= mid_c:
            stage[t] = 2
        elif t >= first_c:
            stage[t] = 1
        else:
            stage[t] = 0
    return stage


def extract_dexarena_proprio(env, act_dim: int) -> np.ndarray:
    """Extract robot [qpos, qvel] matching dexarena_prepare.py (first 2*act_dim of state)."""
    base = env.unwrapped
    agent = base.agent
    qpos = agent.robot.get_qpos().detach().cpu().numpy().reshape(-1).astype(np.float32)
    qvel = agent.robot.get_qvel().detach().cpu().numpy().reshape(-1).astype(np.float32)
    prop = np.concatenate([qpos[:act_dim], qvel[:act_dim]], axis=0)
    if prop.shape[0] != 2 * act_dim:
        raise RuntimeError(f"proprio dim {prop.shape[0]} != 2*act_dim {2*act_dim}")
    return prop


def extract_dexarena_rgb(obs: dict, cam_names: List[str], img_size: int = IMG_SIZE) -> np.ndarray:
    """Extract (V, H, W, 3) uint8 RGB frames matching video_manifest cam order."""
    sd = obs.get("sensor_data", {})
    frames = []
    for cname in cam_names:
        payload = sd.get(cname)
        if payload is None or "rgb" not in payload:
            raise KeyError(f"Missing camera '{cname}' in sensor_data keys={list(sd.keys())}")
        rgb = payload["rgb"]
        if hasattr(rgb, "detach"):
            rgb = rgb.detach().cpu().numpy()
        rgb = np.asarray(rgb)
        if rgb.ndim == 4 and rgb.shape[0] == 1:
            rgb = rgb[0]
        rgb = rgb[..., :3]
        if rgb.dtype != np.uint8:
            if np.issubdtype(rgb.dtype, np.floating) and float(np.nanmax(rgb)) <= 1.0:
                rgb = rgb * 255.0
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        if rgb.shape[0] != img_size or rgb.shape[1] != img_size:
            rgb = np.asarray(Image.fromarray(rgb).resize((img_size, img_size), Image.BILINEAR), dtype=np.uint8)
        frames.append(rgb)
    return np.stack(frames, axis=0)


def make_dexarena_eval_env(
    env_id: str,
    robot_uids: str,
    control_mode: str,
    family: str,
    max_episode_steps: int = 300,
    sim_backend: str = "physx_cpu",
    render_backend: str = "sapien_cuda",
):
    """Create a ManiSkill3 env with DexArena's exact family camera rig mounted as sensors."""
    import gymnasium as gym
    import tasks  # noqa: F401
    from mani_skill.utils.registration import REGISTERED_ENVS
    from data_gen.render.camera_rigs import rig_cameras

    spec = copy.copy(REGISTERED_ENVS[env_id])

    class _RigSensorEnv(spec.cls):
        @property
        def _default_sensor_configs(self):
            return rig_cameras(self, family)

    spec.cls = _RigSensorEnv
    gym_spec = replace(gym.spec(env_id), entry_point=spec.make)
    env = gym.make(
        gym_spec,
        num_envs=1,
        obs_mode="rgb",
        control_mode=control_mode,
        robot_uids=robot_uids,
        reward_mode="sparse",
        render_mode="rgb_array",
        sim_backend=sim_backend,
        render_backend=render_backend,
        max_episode_steps=max_episode_steps,
        reconfiguration_freq=1,
    )
    return env


def scale_dexarena_friction(env, factor: float) -> int:
    """Scale static & dynamic friction on robot hand pads and dynamic scene objects."""
    if abs(factor - 1.0) < 1e-6:
        return 0
    base = env.unwrapped
    n_scaled = 0
    seen_mats = set()

    def _scale_link_or_actor(obj):
        nonlocal n_scaled
        objs = getattr(obj, "_objs", [obj])
        for o in objs:
            shapes = []
            if hasattr(o, "get_collision_shapes"):
                shapes = o.get_collision_shapes()
            elif hasattr(o, "find_component_by_type"):
                try:
                    import sapien.physx as px
                    comp = o.find_component_by_type(px.PhysxRigidBaseComponent)
                    if comp is not None:
                        shapes = comp.get_collision_shapes()
                except Exception:
                    pass
            for sh in shapes:
                try:
                    mat = sh.get_physical_material()
                    if mat is None or id(mat) in seen_mats:
                        continue
                    seen_mats.add(id(mat))
                    mat.static_friction = float(mat.static_friction) * factor
                    mat.dynamic_friction = float(mat.dynamic_friction) * factor
                    n_scaled += 1
                except Exception:
                    pass

    # Scale robot links (especially fingertip elastomer pads)
    agent = base.agent
    for ag in list(getattr(agent, "agents", None) or [agent]):
        for lk in ag.robot.get_links():
            _scale_link_or_actor(lk)
    # Scale dynamic scene actors and articulated objects
    for actor in base.scene.actors.values():
        _scale_link_or_actor(actor)
    for art in base.scene.articulations.values():
        for lk in art.get_links():
            _scale_link_or_actor(lk)
    return n_scaled


def apply_tactile_mode_dexarena(tac_hist: np.ndarray, mode: str) -> np.ndarray:
    """Apply normal / zero / cyclic 5-finger permute to (3, 12, 4) tactile history."""
    if mode == "normal":
        return tac_hist
    if mode == "zero":
        return np.zeros_like(tac_hist)
    if mode == "permute":
        out = tac_hist.copy()
        out[:, [1, 2, 3, 4, 5], :] = tac_hist[:, [2, 3, 4, 5, 1], :]
        out[:, [7, 8, 9, 10, 11], :] = tac_hist[:, [8, 9, 10, 11, 7], :]
        return out
    raise ValueError(f"Unknown tactile_mode: {mode}")


def _install_cpu_novis_shim() -> None:
    """Disable visual mesh/material creation for pure-CPU PhysX-5 physics replay.

    Collision geometry, masses, inertias, friction, joints, and contact impulses are
    100% untouched; only GPU-dependent Vulkan RenderMaterial/visual builders are no-ops.
    """
    import sapien
    import sapien.wrapper.actor_builder as sab
    import sapien.wrapper.urdf_loader as ul
    from mani_skill.utils.building import _mjcf_loader as ml
    from mani_skill.utils.building import actor_builder as ab
    from mani_skill.utils.building import articulation_builder as arb

    if getattr(sapien.render, "_dextac_novis_installed", False):
        return

    class _DummyMat:
        def __init__(self, *a, **kw):
            for k, v in kw.items():
                object.__setattr__(self, k, v)

        def __setattr__(self, k, v):
            object.__setattr__(self, k, v)

    sapien.render.RenderMaterial = _DummyMat
    sapien.render.RenderTexture2D = _DummyMat
    ul.RenderMaterial = _DummyMat
    ul.RenderTexture2D = _DummyMat
    ml.RenderMaterial = _DummyMat
    ml.RenderTexture2D = _DummyMat

    _orig_build_link = ul.URDFLoader._build_link

    def _build_link_novis(self, link, link_builder):
        orig_vis = link.visuals
        link.visuals = []
        try:
            return _orig_build_link(self, link, link_builder)
        finally:
            link.visuals = orig_vis

    ul.URDFLoader._build_link = _build_link_novis

    for cls in (
        sab.ActorBuilder,
        ab.ActorBuilder,
        arb.ArticulationBuilder,
        arb.LinkBuilder,
        sapien.Entity,
        sapien.ArticulationBuilder,
    ):
        for m in list(dir(cls)):
            if m.startswith("add_") and "visual" in m:
                try:
                    setattr(cls, m, lambda self, *a, **kw: None)
                except Exception:
                    pass
    sapien.render._dextac_novis_installed = True


def _make_cpu_physics_env(idn: Dict[str, Any]):
    """Build pure-physics CPU ManiSkill3 env (render_mode=None -> zero Vulkan/GPU needed!)."""
    _install_cpu_novis_shim()
    import gymnasium as gym
    import tasks  # noqa: F401

    env_id = str(idn["env_id"])
    raw_kwargs = idn.get("env_kwargs") or "{}"
    env_kwargs = json.loads(raw_kwargs) if isinstance(raw_kwargs, str) else dict(raw_kwargs)
    env_kwargs.pop("human_render_camera_configs", None)
    robot_uids = idn.get("robot_uids")
    if robot_uids and "robot_uids" not in env_kwargs:
        env_kwargs["robot_uids"] = str(robot_uids)
    return gym.make(
        env_id,
        num_envs=1,
        obs_mode="state",
        control_mode=str(idn.get("control_mode", "pd_joint_pos")),
        reward_mode=str(idn.get("reward_mode", "sparse")),
        render_mode=None,
        sim_backend="physx_cpu",
        render_backend="none",
        max_episode_steps=1_000_000,
        **env_kwargs,
    )


