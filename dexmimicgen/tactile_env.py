"""Unified Visuo-Tactile + Multi-Stage Long-Horizon Wrapper for DexMimicGen.

Faithfully generalizes VisuoTacMimic's contact-frame per-finger tactile proxy
(PadSensor: [contact_flag, log1p(|F_n|), log1p(||F_t||)], 50 N saturation,
3-frame temporal history) plus friction-cone shear ratio to bimanual 5-finger
dexterous hands (both PandaDexRH/LH and GR1ArmsOnly Inspire hands), alongside:
  - Exact 4-stage physical progress predicates per task
  - Deterministic visual occlusion / blackout & low-friction stress hooks
  - Exact tactile negative-control transforms (normal / zero / permute)
  - Bit-exact initial-state SHA-256 verification for paired multi-arm evals
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import h5py
import mujoco
import numpy as np
import robosuite
import dexmimicgen  # noqa: F401  (registers DexMimicGen envs)

HISTORY = 3
PADS = 12  # 6 pads/hand x 2 hands: [palm, thumb, index, middle, ring, pinky] x (R, L)
CHANNELS = 4  # [contact_flag, norm_log_fn, norm_log_ft, norm_shear_ratio]
SATURATION_N = 50.0
LOG_SAT = math.log1p(SATURATION_N)

PAD_NAMES = [
    "R_palm", "R_thumb", "R_index", "R_middle", "R_ring", "R_pinky",
    "L_palm", "L_thumb", "L_index", "L_middle", "L_ring", "L_pinky",
]
# Within-hand cyclic finger permutation (keeps palms fixed, shifts thumb->index->middle->ring->pinky->thumb)
PERMUTE_IDX = np.array([0, 2, 3, 4, 5, 1, 6, 8, 9, 10, 11, 7], dtype=np.int64)

TASK_STAGE_NAMES = {
    "TwoArmBoxCleanup": ["approach_lid", "lift_lid", "align_over_box", "seat_lid_success"],
    "TwoArmDrawerCleanup": ["open_drawer", "grasp_mug", "place_mug_in_drawer", "close_drawer_success"],
    "TwoArmCanSortRandom": ["lift_can", "bimanual_handover", "align_target_bin", "sort_can_success"],
    "TwoArmCanSortBlue": ["lift_can", "bimanual_handover", "align_target_bin", "sort_can_success"],
    "TwoArmCanSortRed": ["lift_can", "bimanual_handover", "align_target_bin", "sort_can_success"],
    "TwoArmPouring": ["lift_cup", "approach_bowl", "pour_ball_in_bowl", "seat_bowl_success"],
    "TwoArmCoffee": ["grasp_lift_pod", "align_pod_holder", "insert_pod_in_holder", "close_lid_success"],
    "TwoArmThreading": ["lift_needle", "lift_tripod", "align_needle_ring", "thread_needle_success"],
    "TwoArmThreePieceAssembly": ["lift_piece1", "assemble_piece1", "lift_piece2", "assemble_piece2_success"],
    "TwoArmLiftTray": ["grasp_cube", "place_one_cube_in_tray", "place_both_cubes_in_tray", "lift_tray_success"],
    "TwoArmTransport": ["remove_lid", "clear_trash_or_lift_payload", "trash_cleared_payload_lifted", "transport_success"],
}


def load_env_meta(hdf5_path: str) -> dict:
    with h5py.File(hdf5_path, "r") as f:
        return json.loads(f["data"].attrs["env_args"])


def make_dexmg_env(
    hdf5_path: str,
    has_offscreen_renderer: bool = False,
    use_camera_obs: bool = False,
    camera_heights: int = 256,
    camera_widths: int = 256,
    render_gpu_device_id: int = -1,
):
    env_meta = load_env_meta(hdf5_path)
    env_name = env_meta["env_name"]
    env_kwargs = dict(env_meta["env_kwargs"])
    env_kwargs.pop("env_lang", None)
    env_kwargs["has_renderer"] = False
    env_kwargs["has_offscreen_renderer"] = has_offscreen_renderer
    env_kwargs["use_camera_obs"] = use_camera_obs
    env_kwargs["ignore_done"] = True
    env_kwargs["render_gpu_device_id"] = render_gpu_device_id
    if has_offscreen_renderer:
        env_kwargs["camera_heights"] = camera_heights
        env_kwargs["camera_widths"] = camera_widths
    env = robosuite.make(env_name, **env_kwargs)
    return env, env_meta


def _sync_can_color_flag(env) -> None:
    """Restore env.is_red from MuJoCo geom_rgba after XML reload on TwoArmCanSortRandom."""
    if not hasattr(env, "is_red"):
        return
    m = env.sim.model
    for gi in range(m.ngeom):
        name = m.geom_id2name(gi) or ""
        if name.startswith("cube") and "vis" in name:
            rgba = m.geom_rgba[gi]
            env.is_red = bool(rgba[0] > rgba[2])
            return
    for gi in range(m.ngeom):
        name = m.geom_id2name(gi) or ""
        if name.startswith("cube"):
            rgba = m.geom_rgba[gi]
            if abs(rgba[0] - rgba[2]) > 0.05:
                env.is_red = bool(rgba[0] > rgba[2])
                return


def reset_env_to_demo_state(
    env,
    state_vec: np.ndarray,
    model_xml: Optional[str] = None,
    ep_meta: Optional[str] = None,
) -> str:
    """Reset simulator deterministically to a saved state and return its SHA-256 hash."""
    if model_xml is not None:
        if ep_meta is not None:
            meta = json.loads(ep_meta) if isinstance(ep_meta, str) else ep_meta
            if hasattr(env, "set_ep_meta"):
                env.set_ep_meta(meta)
            elif hasattr(env, "set_attrs_from_ep_meta"):
                env.set_attrs_from_ep_meta(meta)
        env.reset()
        xml = env.edit_model_xml(model_xml)
        env.reset_from_xml_string(xml)
        env.sim.reset()
        if hasattr(env, "transport") and hasattr(env.transport, "update_sim"):
            env.transport.update_sim(sim=env.sim)
    env.sim.set_state_from_flattened(state_vec)
    env.sim.forward()
    _sync_can_color_flag(env)
    if hasattr(env, "update_sites"):
        env.update_sites()
    if hasattr(env, "update_state"):
        env.update_state()
    flat = np.asarray(env.sim.get_state().flatten(), dtype=np.float64)
    return hashlib.sha256(flat.tobytes()).hexdigest()


def apply_tactile_mode(hist: np.ndarray, mode: str) -> np.ndarray:
    """Apply tactile negative control to history array of shape (..., PADS, CHANNELS)."""
    if mode == "normal":
        return hist
    if mode == "zero":
        return np.zeros_like(hist)
    if mode == "permute":
        return hist[..., PERMUTE_IDX, :].copy()
    raise ValueError(f"Unknown tactile_mode: {mode}")


class DexHandTactileSensor:
    """12-pad bimanual contact-frame tactile sensor (6 anatomical zones x 2 hands)."""

    def __init__(self, env):
        self.env = env
        self._geom_to_pad: Dict[int, int] = {}
        self._geom_side: Dict[int, int] = {}  # 0=Right, 1=Left
        self._object_geoms: set[int] = set()
        self._table_geoms: set[int] = set()
        self._history = np.zeros((HISTORY, PADS, CHANNELS), dtype=np.float32)
        self.rebuild_index()

    def rebuild_index(self) -> None:
        """Rebuild geom-ID lookup tables (must be called after reset_from_xml_string)."""
        m = self.env.sim.model
        self._geom_to_pad.clear()
        self._geom_side.clear()
        self._object_geoms.clear()
        self._table_geoms.clear()

        part_order = ["palm", "thumb", "index", "middle", "ring", "pinky"]

        for gi in range(m.ngeom):
            name = m.geom_id2name(gi)
            if not name:
                continue
            low = name.lower()
            is_col = (int(m.geom_contype[gi]) != 0 or int(m.geom_conaffinity[gi]) != 0)
            if not is_col:
                continue

            if "gripper" in low or any(p in low for p in ("thumb", "index", "middle", "ring", "pinky", "palm")):
                # Determine side cleanly across PandaDexRH/LH, GR1ArmsOnly/GR1FixedLowerBody, and Panda x2
                is_left = ("_l_" in low) or ("_left_" in low) or low.startswith("gripper1_")
                is_right = (("_r_" in low) or ("_right_" in low) or low.startswith("gripper0_")) and not is_left
                if not is_left and not is_right:
                    continue
                side = 1 if is_left else 0
                part_idx = -1
                for pi, part in enumerate(part_order):
                    if part in low:
                        part_idx = pi
                        break
                if part_idx < 0:
                    # Map Panda 2-finger gripper geoms into canonical pads (hand->palm, finger1->thumb, finger2->index)
                    if "finger1" in low:
                        part_idx = 1
                    elif "finger2" in low:
                        part_idx = 2
                    elif "hand" in low:
                        part_idx = 0
                if part_idx >= 0:
                    pad_id = side * 6 + part_idx
                    self._geom_to_pad[gi] = pad_id
                    self._geom_side[gi] = side
            elif "table" in low or "floor" in low:
                self._table_geoms.add(gi)
            elif not any(k in low for k in ("robot", "mount", "base", "torso", "head", "leg")):
                self._object_geoms.add(gi)

    def reset(self) -> np.ndarray:
        self.rebuild_index()
        self._history.fill(0.0)
        return self.read()

    def read(self) -> np.ndarray:
        """Compute current tactile frame (12, 4) and push into 3-frame rolling history."""
        m = self.env.sim.model._model
        d = self.env.sim.data._data
        fn_sum = np.zeros(PADS, dtype=np.float64)
        ft_sum = np.zeros(PADS, dtype=np.float64)
        f6 = np.zeros(6, dtype=np.float64)

        ncon = int(d.ncon)
        for ci in range(ncon):
            con = d.contact[ci]
            g1 = int(con.geom1)
            g2 = int(con.geom2)
            p1 = self._geom_to_pad.get(g1, -1)
            p2 = self._geom_to_pad.get(g2, -1)
            if p1 < 0 and p2 < 0:
                continue
            # Ignore self-collision within the same hand
            if p1 >= 0 and p2 >= 0 and self._geom_side[g1] == self._geom_side[g2]:
                continue
            mujoco.mj_contactForce(m, d, ci, f6)
            fn = abs(float(f6[0]))
            ft = math.hypot(float(f6[1]), float(f6[2]))
            if p1 >= 0:
                fn_sum[p1] += fn
                ft_sum[p1] += ft
            if p2 >= 0:
                fn_sum[p2] += fn
                ft_sum[p2] += ft

        frame = np.zeros((PADS, CHANNELS), dtype=np.float32)
        contact = fn_sum > 1e-4
        frame[contact, 0] = 1.0
        frame[contact, 1] = np.log1p(np.minimum(fn_sum[contact], SATURATION_N)) / LOG_SAT
        frame[contact, 2] = np.log1p(np.minimum(ft_sum[contact], SATURATION_N)) / LOG_SAT
        frame[contact, 3] = np.minimum(ft_sum[contact] / (fn_sum[contact] + 0.5), 2.0) / 2.0

        self._history[:-1] = self._history[1:]
        self._history[-1] = frame
        return self._history.copy()

    def hand_object_contact_forces(self) -> Tuple[float, float]:
        """Return (right_hand_obj_fn, left_hand_obj_fn) excluding table contacts."""
        m = self.env.sim.model._model
        d = self.env.sim.data._data
        r_fn = 0.0
        l_fn = 0.0
        f6 = np.zeros(6, dtype=np.float64)
        for ci in range(int(d.ncon)):
            con = d.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            if g1 in self._geom_side and g2 in self._object_geoms:
                mujoco.mj_contactForce(m, d, ci, f6)
                if self._geom_side[g1] == 0:
                    r_fn += abs(float(f6[0]))
                else:
                    l_fn += abs(float(f6[0]))
            elif g2 in self._geom_side and g1 in self._object_geoms:
                mujoco.mj_contactForce(m, d, ci, f6)
                if self._geom_side[g2] == 0:
                    r_fn += abs(float(f6[0]))
                else:
                    l_fn += abs(float(f6[0]))
        return r_fn, l_fn


def extract_proprio(obs: dict, env_name: str) -> np.ndarray:
    """Extract always-live proprioceptive vector (EEF poses + finger qpos/qvel + arm qpos)."""
    if env_name in ("TwoArmBoxCleanup", "TwoArmDrawerCleanup", "TwoArmThreading", "TwoArmThreePieceAssembly"):
        keys = [
            "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_gripper_qvel", "robot0_joint_pos",
            "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos", "robot1_gripper_qvel", "robot1_joint_pos",
        ]
    elif env_name.startswith("TwoArmCanSort") or env_name in ("TwoArmPouring", "TwoArmCoffee"):
        keys = [
            "robot0_right_eef_pos", "robot0_right_eef_quat", "robot0_right_gripper_qpos", "robot0_right_gripper_qvel",
            "robot0_left_eef_pos", "robot0_left_eef_quat", "robot0_left_gripper_qpos", "robot0_left_gripper_qvel",
            "robot0_joint_pos",
        ]
    elif env_name in ("TwoArmLiftTray", "TwoArmTransport"):
        if "robot0_right_eef_pos" in obs:
            keys = [
                "robot0_right_eef_pos", "robot0_right_eef_quat", "robot0_right_gripper_qpos", "robot0_right_gripper_qvel",
                "robot0_left_eef_pos", "robot0_left_eef_quat", "robot0_left_gripper_qpos", "robot0_left_gripper_qvel",
                "robot0_joint_pos",
            ]
        else:
            keys = [
                "robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "robot0_gripper_qvel", "robot0_joint_pos",
                "robot1_eef_pos", "robot1_eef_quat", "robot1_gripper_qpos", "robot1_gripper_qvel", "robot1_joint_pos",
            ]
    else:
        raise ValueError(f"Unsupported env_name: {env_name}")
    parts = [np.asarray(obs[k], dtype=np.float32).ravel() for k in keys]
    return np.concatenate(parts, axis=0)


def extract_visual_state(env, env_name: str) -> np.ndarray:
    """Extract perceived object 6D pose / scene state (occludable visual stream)."""
    d = env.sim.data
    m = env.sim.model
    if env_name == "TwoArmBoxCleanup":
        box_bid = env.obj_body_id["box"]
        lid_bid = env.obj_body_id["lid"]
        box_pos = np.asarray(d.body_xpos[box_bid], dtype=np.float32)
        box_quat = np.asarray(d.body_xquat[box_bid], dtype=np.float32)
        lid_pos = np.asarray(d.body_xpos[lid_bid], dtype=np.float32)
        lid_quat = np.asarray(d.body_xquat[lid_bid], dtype=np.float32)
        rel = lid_pos - box_pos
        return np.concatenate([box_pos, box_quat, lid_pos, lid_quat, rel], axis=0)

    if env_name == "TwoArmDrawerCleanup":
        drw_bid = env.obj_body_id["drawer"]
        mug_bid = env.obj_body_id["object"]
        drw_pos = np.asarray(d.body_xpos[drw_bid], dtype=np.float32)
        drw_bot = np.asarray(d.geom_xpos[env.drawer_bottom_geom_id], dtype=np.float32)
        drw_q = np.array([float(d.qpos[env.drawer_qpos_addr])], dtype=np.float32)
        mug_pos = np.asarray(d.body_xpos[mug_bid], dtype=np.float32)
        mug_quat = np.asarray(d.body_xquat[mug_bid], dtype=np.float32)
        rel = mug_pos - drw_bot
        return np.concatenate([drw_pos, drw_bot, drw_q, mug_pos, mug_quat, rel], axis=0)

    if env_name.startswith("TwoArmCanSort"):
        can_bid = env.obj_body_id["can"]
        red_bid = env.obj_body_id["red_box"]
        blu_bid = env.obj_body_id["blue_box"]
        can_pos = np.asarray(d.body_xpos[can_bid], dtype=np.float32)
        can_quat = np.asarray(d.body_xquat[can_bid], dtype=np.float32)
        red_pos = np.asarray(d.body_xpos[red_bid], dtype=np.float32)
        blu_pos = np.asarray(d.body_xpos[blu_bid], dtype=np.float32)
        is_red = 1.0 if bool(env.is_red) else 0.0
        tgt_pos = red_pos if bool(env.is_red) else blu_pos
        rel = can_pos - tgt_pos
        return np.concatenate([can_pos, can_quat, red_pos, blu_pos, tgt_pos, rel, np.array([is_red], dtype=np.float32)], axis=0)

    if env_name == "TwoArmPouring":
        cup_pos = np.asarray(d.body_xpos[env.obj_body_id["cup"]], dtype=np.float32)
        cup_quat = np.asarray(d.body_xquat[env.obj_body_id["cup"]], dtype=np.float32)
        ball_pos = np.asarray(d.body_xpos[env.obj_body_id["ball"]], dtype=np.float32)
        bowl_pos = np.asarray(d.body_xpos[env.obj_body_id["bowl"]], dtype=np.float32)
        bowl_quat = np.asarray(d.body_xquat[env.obj_body_id["bowl"]], dtype=np.float32)
        pad_pos = np.asarray(d.body_xpos[env.obj_body_id["pad"]], dtype=np.float32)
        return np.concatenate([cup_pos, cup_quat, ball_pos, bowl_pos, bowl_quat, pad_pos, cup_pos - bowl_pos, bowl_pos - pad_pos], axis=0)

    if env_name == "TwoArmCoffee":
        pod_pos = np.asarray(d.body_xpos[env.obj_body_id["coffee_pod"]], dtype=np.float32)
        pod_quat = np.asarray(d.body_xquat[env.obj_body_id["coffee_pod"]], dtype=np.float32)
        hld_pos = np.asarray(d.body_xpos[env.obj_body_id["coffee_pod_holder"]], dtype=np.float32)
        lid_pos = np.asarray(d.body_xpos[env.obj_body_id["coffee_machine_lid"]], dtype=np.float32)
        hinge_q = np.array([float(d.qpos[env.hinge_qpos_addr])], dtype=np.float32)
        return np.concatenate([pod_pos, pod_quat, hld_pos, lid_pos, hinge_q, pod_pos - hld_pos], axis=0)

    if env_name == "TwoArmThreading":
        ndl_pos = np.asarray(d.body_xpos[env.obj_body_id["needle"]], dtype=np.float32)
        ndl_quat = np.asarray(d.body_xquat[env.obj_body_id["needle"]], dtype=np.float32)
        trp_pos = np.asarray(d.body_xpos[env.obj_body_id["tripod"]], dtype=np.float32)
        trp_quat = np.asarray(d.body_xquat[env.obj_body_id["tripod"]], dtype=np.float32)
        tip_pos = np.asarray(d.geom_xpos[m.geom_name2id("needle_obj_needle")], dtype=np.float32)
        ring_pos = np.mean([d.geom_xpos[m.geom_name2id(f"tripod_obj_ring_{i}")] for i in range(env.tripod.num_ring_geoms)], axis=0).astype(np.float32)
        return np.concatenate([ndl_pos, ndl_quat, trp_pos, trp_quat, tip_pos, ring_pos, tip_pos - ring_pos], axis=0)

    if env_name == "TwoArmThreePieceAssembly":
        b_pos = np.asarray(d.body_xpos[env.obj_body_id["base"]], dtype=np.float32)
        p1_pos = np.asarray(d.body_xpos[env.obj_body_id["piece_1"]], dtype=np.float32)
        p1_quat = np.asarray(d.body_xquat[env.obj_body_id["piece_1"]], dtype=np.float32)
        p2_pos = np.asarray(d.body_xpos[env.obj_body_id["piece_2"]], dtype=np.float32)
        p2_quat = np.asarray(d.body_xquat[env.obj_body_id["piece_2"]], dtype=np.float32)
        return np.concatenate([b_pos, p1_pos, p1_quat, p2_pos, p2_quat, p1_pos - b_pos, p2_pos - p1_pos], axis=0)

    if env_name == "TwoArmLiftTray":
        pot_pos = np.asarray(d.body_xpos[env.pot_body_id], dtype=np.float32)
        pot_quat = np.asarray(d.body_xquat[env.pot_body_id], dtype=np.float32)
        h0_pos = np.asarray(d.site_xpos[env.handle0_site_id], dtype=np.float32)
        h1_pos = np.asarray(d.site_xpos[env.handle1_site_id], dtype=np.float32)
        o0_pos = np.asarray(d.body_xpos[env.obj0_id], dtype=np.float32)
        o0_quat = np.asarray(d.body_xquat[env.obj0_id], dtype=np.float32)
        o1_pos = np.asarray(d.body_xpos[env.obj1_id], dtype=np.float32)
        o1_quat = np.asarray(d.body_xquat[env.obj1_id], dtype=np.float32)
        return np.concatenate([pot_pos, pot_quat, h0_pos, h1_pos, o0_pos, o0_quat, o1_pos, o1_quat, o0_pos - pot_pos, o1_pos - pot_pos], axis=0)

    if env_name == "TwoArmTransport":
        lid_bid = m.body_name2id(env.transport.objects["lid"].root_body)
        pay_bid = m.body_name2id(env.transport.objects["payload"].root_body)
        trsh_bid = m.body_name2id(env.transport.objects["trash"].root_body)
        sbin_bid = m.body_name2id(env.transport.objects["start_bin"].root_body)
        tbin_bid = m.body_name2id(env.transport.objects["target_bin"].root_body)
        trbin_bid = m.body_name2id(env.transport.objects["trash_bin"].root_body)
        lid_pos = np.asarray(d.body_xpos[lid_bid], dtype=np.float32)
        lid_quat = np.asarray(d.body_xquat[lid_bid], dtype=np.float32)
        pay_pos = np.asarray(d.body_xpos[pay_bid], dtype=np.float32)
        pay_quat = np.asarray(d.body_xquat[pay_bid], dtype=np.float32)
        trsh_pos = np.asarray(d.body_xpos[trsh_bid], dtype=np.float32)
        trsh_quat = np.asarray(d.body_xquat[trsh_bid], dtype=np.float32)
        sbin_pos = np.asarray(d.body_xpos[sbin_bid], dtype=np.float32)
        tbin_pos = np.asarray(d.body_xpos[tbin_bid], dtype=np.float32)
        trbin_pos = np.asarray(d.body_xpos[trbin_bid], dtype=np.float32)
        return np.concatenate([lid_pos, lid_quat, pay_pos, pay_quat, trsh_pos, trsh_quat, sbin_pos, tbin_pos, trbin_pos, pay_pos - tbin_pos, trsh_pos - trbin_pos], axis=0)

    raise ValueError(f"Unsupported env_name: {env_name}")


@dataclass
class StageStatus:
    stage_flags: Tuple[bool, bool, bool, bool]  # (s1, s2, s3, s4_success)
    active_stage: int  # 0..3 (current macro goal index)
    holding_obj: bool
    r_obj_fn: float
    l_obj_fn: float


def compute_stage_status(env, env_name: str, sensor: DexHandTactileSensor) -> StageStatus:
    """Compute exact physical 4-stage progress predicates for evaluation & training labels."""
    d = env.sim.data
    m = env.sim.model
    r_fn, l_fn = sensor.hand_object_contact_forces()
    table_z = float(env.table_offset[2]) if hasattr(env, "table_offset") else float(env.table_offsets[0, 2])
    s4 = bool(env._check_success())

    if env_name == "TwoArmBoxCleanup":
        box_base = np.asarray(d.geom_xpos[m.geom_name2id("box_obj_base")], dtype=np.float64)
        lid_pos = np.asarray(d.body_xpos[env.obj_body_id["lid"]], dtype=np.float64)
        xy_dist = float(np.linalg.norm(box_base[:2] - lid_pos[:2]))
        s1 = (r_fn + l_fn > 0.25) or (lid_pos[2] > table_z + 0.04)
        s2 = lid_pos[2] > table_z + 0.09
        s3 = (xy_dist < 0.075) and (lid_pos[2] > table_z + 0.06)
        holding = (r_fn + l_fn > 0.25) and (lid_pos[2] > table_z + 0.04)
        if s4:
            active = 3
        elif s3:
            active = 3
        elif s2:
            active = 2
        elif s1:
            active = 1
        else:
            active = 0
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    if env_name == "TwoArmDrawerCleanup":
        drw_q = float(d.qpos[env.drawer_qpos_addr])
        mug_pos = np.asarray(d.body_xpos[env.obj_body_id["object"]], dtype=np.float64)
        s1 = drw_q <= -0.085  # drawer pulled open (>= 8.5 cm)
        # Resting mug center is table_z + 0.078 (0.778); lifted cleanly is >= table_z + 0.14 (0.84)
        s2 = mug_pos[2] > table_z + 0.14
        s3 = bool(env._check_object())  # mug inside drawer bottom
        holding = (l_fn > 0.25) and (mug_pos[2] > table_z + 0.11)
        if s4 or s3:
            active = 3  # push drawer closed
        elif s1 and s2:
            active = 2  # drawer open & mug lifted -> place mug in drawer
        elif s1 or s2:
            active = 1  # one bimanual precondition done -> finish opening/lifting
        else:
            active = 0  # approach & open drawer / grasp mug
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    if env_name.startswith("TwoArmCanSort"):
        can_pos = np.asarray(d.body_xpos[env.obj_body_id["can"]], dtype=np.float64)
        tgt_geom = "red_box_base" if bool(env.is_red) else "blue_box_base"
        tgt_base = np.asarray(d.geom_xpos[m.geom_name2id(tgt_geom)], dtype=np.float64)
        xy_dist = float(np.linalg.norm(can_pos[:2] - tgt_base[:2]))
        s1 = can_pos[2] > table_z + 0.125
        s2 = (l_fn > 0.20) or (can_pos[1] > 0.05 and can_pos[2] > table_z + 0.11)
        s3 = xy_dist < 0.13
        holding = (r_fn + l_fn > 0.20) and (can_pos[2] > table_z + 0.11)
        if s4 or s3:
            active = 3
        elif s2:
            active = 2
        elif s1:
            active = 1
        else:
            active = 0
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    if env_name == "TwoArmPouring":
        cup_pos = np.asarray(d.body_xpos[env.obj_body_id["cup"]], dtype=np.float64)
        ball_pos = np.asarray(d.body_xpos[env.obj_body_id["ball"]], dtype=np.float64)
        bowl_pos = np.asarray(d.body_xpos[env.obj_body_id["bowl"]], dtype=np.float64)
        s1 = cup_pos[2] > table_z + 0.08
        s2 = s1 and (float(np.linalg.norm(cup_pos[:2] - bowl_pos[:2])) < 0.14)
        s3 = bool(env.check_contact(env.bowl, env.ball)) and (float(np.linalg.norm(bowl_pos[:2] - ball_pos[:2])) < 0.10)
        holding = (r_fn + l_fn > 0.20) and (cup_pos[2] > table_z + 0.06)
        active = 3 if (s4 or s3) else (2 if s2 else (1 if s1 else 0))
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    if env_name == "TwoArmCoffee":
        pod_pos = np.asarray(d.body_xpos[env.obj_body_id["coffee_pod"]], dtype=np.float64)
        hld_pos = np.asarray(d.body_xpos[env.obj_body_id["coffee_pod_holder"]], dtype=np.float64)
        s1 = (r_fn + l_fn > 0.20) or (pod_pos[2] > table_z + 0.06)
        s2 = (pod_pos[2] > table_z + 0.10) or (float(np.linalg.norm(pod_pos[:2] - hld_pos[:2])) < 0.12)
        s3 = bool(env._check_pod())
        holding = (r_fn + l_fn > 0.20) and (pod_pos[2] > table_z + 0.05)
        active = 3 if (s4 or s3) else (2 if s2 else (1 if s1 else 0))
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    if env_name == "TwoArmThreading":
        ndl_pos = np.asarray(d.body_xpos[env.obj_body_id["needle"]], dtype=np.float64)
        trp_pos = np.asarray(d.body_xpos[env.obj_body_id["tripod"]], dtype=np.float64)
        tip_pos = np.asarray(d.geom_xpos[m.geom_name2id("needle_obj_needle")], dtype=np.float64)
        ring_pos = np.mean([d.geom_xpos[m.geom_name2id(f"tripod_obj_ring_{i}")] for i in range(env.tripod.num_ring_geoms)], axis=0)
        s1 = ndl_pos[2] > table_z + 0.06
        s2 = trp_pos[2] > table_z + 0.125
        s3 = float(np.linalg.norm(tip_pos - ring_pos)) < 0.08
        holding = (r_fn + l_fn > 0.15) and (s1 or s2)
        active = 3 if (s4 or s3) else (2 if (s1 and s2) else (1 if (s1 or s2) else 0))
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    if env_name == "TwoArmThreePieceAssembly":
        p1_pos = np.asarray(d.body_xpos[env.obj_body_id["piece_1"]], dtype=np.float64)
        p2_pos = np.asarray(d.body_xpos[env.obj_body_id["piece_2"]], dtype=np.float64)
        s1 = p1_pos[2] > table_z + 0.08
        s2 = bool(env._check_first_piece_is_assembled())
        s3 = s2 and (p2_pos[2] > table_z + 0.12)
        holding = (r_fn + l_fn > 0.15) and ((p1_pos[2] > table_z + 0.08) or (p2_pos[2] > table_z + 0.12))
        active = 3 if (s4 or s3) else (2 if s2 else (1 if s1 else 0))
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    if env_name == "TwoArmLiftTray":
        table_h = float(d.site_xpos[env.table_top_id][2])
        pot_bot_h = float(d.site_xpos[env.pot_center_id][2] - env.pot.top_offset[2])
        o0_pos = np.asarray(d.body_xpos[env.obj0_id], dtype=np.float64)
        o1_pos = np.asarray(d.body_xpos[env.obj1_id], dtype=np.float64)
        o0_in = bool(env.check_contact("pot_base", env.obj0))
        o1_in = bool(env.check_contact("pot_base", env.obj1))
        s1 = (o0_pos[2] > table_h + 0.06) or (o1_pos[2] > table_h + 0.06) or o0_in or o1_in
        s2 = o0_in or o1_in
        s3 = o0_in and o1_in
        holding = (r_fn + l_fn > 0.15) and ((o0_pos[2] > table_h + 0.05) or (o1_pos[2] > table_h + 0.05) or (pot_bot_h > table_h + 0.03))
        active = 3 if (s4 or s3) else (2 if s2 else (1 if s1 else 0))
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    if env_name == "TwoArmTransport":
        trsh_bid = m.body_name2id(env.transport.objects["trash"].root_body)
        trsh_pos = np.asarray(d.body_xpos[trsh_bid], dtype=np.float64)
        lid_off = bool(env._check_lid_on_table())
        pay_lifted = bool(env._check_payload_lifted())
        trash_in = bool(env.transport.trash_in_trash_bin)
        pay_in = bool(env.transport.payload_in_target_bin)
        s1 = lid_off or trash_in or pay_lifted
        s2 = trash_in or pay_lifted
        s3 = (trash_in and pay_lifted) or pay_in
        holding = (r_fn + l_fn > 0.15) and (pay_lifted or (trsh_pos[2] > table_z + 0.06))
        active = 3 if (s4 or s3) else (2 if s2 else (1 if s1 else 0))
        return StageStatus((s1, s2, s3, s4), active, holding, r_fn, l_fn)

    raise ValueError(f"Unsupported env_name: {env_name}")


def scale_contact_friction(env, factor: float) -> None:
    """Scale sliding friction of gripper & movable objects for low-friction stress testing."""
    if abs(factor - 1.0) < 1e-6:
        return
    m = env.sim.model
    for gi in range(m.ngeom):
        name = (m.geom_id2name(gi) or "").lower()
        if any(k in name for k in ("gripper", "lid", "cleanup", "mug", "cube", "drawer", "cup", "ball", "bowl", "pod", "coffee", "needle", "tripod", "piece", "base", "pot", "tray", "obj0", "obj1", "handle", "payload", "trash", "bin", "hammer")):
            m.geom_friction[gi, 0] *= factor
            m.geom_friction[gi, 1] *= factor
    env.sim.forward()


class StressObsController:
    """Deterministic visual occlusion / blackout schedule shared identically across all arms."""

    def __init__(self, condition: str = "normal", seed: int = 0):
        self.condition = condition
        self.rng = np.random.default_rng(seed)
        self._frozen_vis: Optional[np.ndarray] = None
        self._drift: Optional[np.ndarray] = None

    def reset(self, vis_init: np.ndarray) -> Tuple[np.ndarray, float]:
        self._frozen_vis = vis_init.copy()
        self._drift = np.zeros_like(vis_init)
        return vis_init.copy(), 1.0

    def is_occluded(self, step: int) -> bool:
        if self.condition != "occluded":
            return False
        # Periodic deterministic blackout windows during critical grasp/transport/placement phases:
        # Steps [45..95) (2.5s), [135..185) (2.5s), [225..275) (2.5s) at 20 Hz
        return (45 <= step < 95) or (135 <= step < 185) or (225 <= step < 275)

    def observe(self, vis_true: np.ndarray, step: int) -> Tuple[np.ndarray, float]:
        if not self.is_occluded(step):
            self._frozen_vis = vis_true.copy()
            self._drift = np.zeros_like(vis_true)
            return vis_true.copy(), 1.0
        # Visual tracker loses line-of-sight: holds last pose + small sensor jitter
        if self._frozen_vis is None:
            self._frozen_vis = vis_true.copy()
            self._drift = np.zeros_like(vis_true)
        self._drift = np.clip(
            self._drift + self.rng.normal(0.0, 0.0015, size=vis_true.shape).astype(np.float32),
            -0.015,
            0.015,
        )
        return (self._frozen_vis + self._drift).astype(np.float32), 0.0
