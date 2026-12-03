#!/usr/bin/env python3
"""End-to-end HDMLModel training, DAgger refinement, and evaluation for 5-DoF Cluttered Pick-and-Sort.

Pipeline:
  1. Ground SpatialVisualEncoder conv layers on diverse cluttered + grasped MuJoCo scenes.
  2. Collect full 4/4 cluttered trajectories with DART corrective perturbations.
  3. Train genuine HDMLModel (CrossModalFusion + Mamba-3 + FlowPolicy + CfC + HiQCCritic).
  4. Run closed-loop Cartesian-4D DAgger refinement to eliminate covariate shift in clutter.
  5. Evaluate HDMLModel end-to-end from live 112x112 RGB + 13D proprioception and export videos.
"""
from __future__ import annotations

import argparse
from collections import deque
import math
from pathlib import Path
import time
from typing import Any, cast

import cv2
import imageio
import mujoco
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hdml.data.dataset import FastTensorTrajectoryDataset
from hdml.evaluation.pick_sort_env import PickAndSortEnv
from hdml.models.fusion import SpatialVisualEncoder
from hdml.models.hdml_model import HDMLModel
from hdml.training.trainer import HDMLTrainer
from hdml.utils.config import TrainingConfig


def analytic_ik(tgt_pos: np.ndarray) -> np.ndarray:
    """Closed-form 4-DoF IK keeping the parallel gripper vertical."""
    x, y, z = float(tgt_pos[0]), float(tgt_pos[1]), float(tgt_pos[2])
    dy = y + 0.27
    r = math.hypot(x, dy)
    q_base = math.atan2(-x, dy)

    l1 = math.hypot(0.26, 0.22)
    l2 = math.hypot(0.22, 0.14)
    a1 = math.atan2(0.22, 0.26)
    a2 = math.atan2(-0.14, 0.22)

    wz = (z + 0.086) - 0.16
    d = min(l1 + l2 - 0.01, max(0.08, math.hypot(r, wz)))
    cos_b = float(np.clip((l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2), -1.0, 1.0))
    cos_g = float(np.clip((l1 * l1 + d * d - l2 * l2) / (2.0 * l1 * d), -1.0, 1.0))
    theta1 = math.atan2(wz, r) + math.acos(cos_g)
    theta2 = theta1 - (math.pi - math.acos(cos_b))
    q_sh = theta1 - a1
    q_el = (theta2 - a2) - q_sh
    q_wr = -(q_sh + q_el)
    return np.array([q_base, q_sh, q_el, q_wr], dtype=np.float32)


def step_cartesian_on_5dof(
    env: PickAndSortEnv,
    act_4d: np.ndarray,
) -> tuple[np.ndarray, float, bool, dict]:
    """Map 4D [dx, dy, dz, grip] command from current EE pose to 5-DoF joint step."""
    act = np.clip(np.asarray(act_4d, dtype=np.float32), -1.0, 1.0)
    next_ee = np.clip(
        env.get_ee_pos() + act[:3] * 0.08,
        np.array([-0.26, -0.14, 0.015], dtype=np.float32),
        np.array([0.26, 0.18, 0.18], dtype=np.float32),
    )
    q_des = analytic_ik(next_ee)
    dq = np.clip((q_des - env._target_q) / 0.06, -1.0, 1.0)
    obs, rew, _term, trunc, info = env.step(np.append(dq, np.float32(act[3])))
    return obs, float(rew), bool(trunc), info


def world_to_uv(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pos_xyz: np.ndarray,
    img_size: int = 112,
) -> tuple[float, float]:
    """Project 3D world point into overhead_cam normalized [0, 1] (u, v)."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
    fovy = float(model.cam_fovy[cam_id])
    focal = 0.5 * img_size / math.tan(math.radians(fovy) * 0.5)
    p_cam = cam_mat.T @ (pos_xyz - cam_pos)
    u_px = 0.5 * img_size + focal * (float(p_cam[0]) / max(1e-5, float(-p_cam[2])))
    v_px = 0.5 * img_size - focal * (float(p_cam[1]) / max(1e-5, float(-p_cam[2])))
    return float(u_px / img_size), float(v_px / img_size)


def in_bin_resting(env: PickAndSortEnv, cls: int, pos: np.ndarray) -> bool:
    """Return True if object is resting inside its designated color bin."""
    base_bin = env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY
    return float(np.linalg.norm(pos[:2] - base_bin)) < 0.092 and 0.0 < float(pos[2]) < 0.055


def query_stateless_expert(
    env: PickAndSortEnv,
    hold_steps: int,
) -> tuple[np.ndarray, int]:
    """Reactive physical-state Cartesian-4D expert with deterministic leftmost-first rule."""
    objs = env.get_all_objects()
    ee = env.get_ee_pos()
    q_grip = float(np.mean(env.data.qpos[4:6]))
    unsorted = [
        i for i, (cls, pos) in enumerate(objs)
        if float(pos[2]) > 0.0 and not in_bin_resting(env, cls, pos)
    ]
    if not unsorted:
        tgt = np.array([0.0, 0.0, 0.15], dtype=np.float32)
        return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), -1.0).astype(np.float32), 0

    # Strictly require pos[2] > 0.030 (genuinely lifted off table) to transport to bin
    held_idx = -1
    for i in unsorted:
        _cls, pos = objs[i]
        if (
            float(pos[2]) > 0.030
            and q_grip > 0.006
            and float(np.linalg.norm(pos - ee)) < 0.075
        ):
            held_idx = i
            break

    if held_idx >= 0:
        cls, _pos = objs[held_idx]
        base_bin = env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY
        already = sum(
            1
            for j, (cj, pj) in enumerate(objs)
            if j != held_idx and cj == cls and in_bin_resting(env, cj, pj)
        )
        sgn = 1.0 if cls == 0 else -1.0
        slot_off = np.array([0.015 * sgn, -0.026 if already == 0 else 0.026], dtype=np.float32)
        bin_xy = base_bin + slot_off
        d_bin = float(np.linalg.norm(ee[:2] - bin_xy))
        if d_bin >= 0.032:
            if float(ee[2]) < 0.13 and d_bin > 0.065:
                tgt = np.array([ee[0], ee[1], 0.16], dtype=np.float32)
            else:
                tgt = np.array([bin_xy[0], bin_xy[1], 0.16], dtype=np.float32)
            grip = 1.0
        else:
            if float(ee[2]) > 0.092:
                tgt = np.array([bin_xy[0], bin_xy[1], 0.058], dtype=np.float32)
                grip = 1.0
            else:
                tgt = np.array([bin_xy[0], bin_xy[1], 0.15], dtype=np.float32)
                grip = -1.0
        return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), grip).astype(np.float32), 0

    # Retract vertically if open gripper is still low inside either bin
    if float(ee[2]) < 0.125 and (
        float(np.linalg.norm(ee[:2] - env.RED_BIN_XY)) < 0.095
        or float(np.linalg.norm(ee[:2] - env.BLUE_BIN_XY)) < 0.095
    ):
        tgt = np.array([ee[0], ee[1], 0.15], dtype=np.float32)
        return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), -1.0).astype(np.float32), 0

    obj_idx = min(unsorted, key=lambda idx: float(objs[idx][1][0]))
    _cls, pos = objs[obj_idx]
    d_xy = float(np.linalg.norm(ee[:2] - pos[:2]))

    # Recovery if fingers pinched empty air or test-lift failed to raise object
    if q_grip >= 0.0295 or hold_steps > 22:
        tgt = np.array([pos[0], pos[1], 0.12], dtype=np.float32)
        return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), -1.0).astype(np.float32), 0

    if hold_steps >= 11:
        tgt = np.array([ee[0], ee[1], 0.15], dtype=np.float32)
        return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), 1.0).astype(np.float32), hold_steps + 1

    if hold_steps > 0:
        tgt = np.array([pos[0], pos[1], 0.015], dtype=np.float32)
        return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), 1.0).astype(np.float32), hold_steps + 1

    if d_xy >= 0.019:
        tgt = np.array([pos[0], pos[1], 0.14], dtype=np.float32)
        return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), -1.0).astype(np.float32), 0
    if float(ee[2]) > 0.036:
        tgt = np.array([pos[0], pos[1], 0.015], dtype=np.float32)
        return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), -1.0).astype(np.float32), 0

    tgt = np.array([pos[0], pos[1], 0.015], dtype=np.float32)
    return np.append(np.clip((tgt - ee) / 0.04, -1.0, 1.0), 1.0).astype(np.float32), 1


def ground_spatial_visual_encoder(
    visual_encoder: SpatialVisualEncoder,
    device: torch.device,
    num_scenes: int = 2000,
    epochs: int = 32,
    seed: int = 70000,
) -> float:
    """Stage 1: Ground SpatialVisualEncoder conv layers on cluttered & mid-air grasped scenes."""
    env = PickAndSortEnv(image_size=112, max_steps=100, render_rgb=True)
    rng = np.random.default_rng(seed)
    hm_hw = visual_encoder.feat_hw

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, hm_hw, dtype=np.float32),
        np.linspace(0.0, 1.0, hm_hw, dtype=np.float32),
        indexing="ij",
    )
    sigma2 = (1.8 / hm_hw) ** 2

    rgbs: list[np.ndarray] = []
    hms: list[np.ndarray] = []
    aux_targets: list[np.ndarray] = []

    for s in range(num_scenes):
        env.reset(seed=seed + s)
        n_sorted = int(rng.integers(0, 4))
        sorted_idxs = set(int(x) for x in rng.choice(4, size=n_sorted, replace=False))
        for idx in sorted_idxs:
            adr, cls = env._obj_qpos_adrs[idx]
            base_bin = env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY
            sgn = 1.0 if cls == 0 else -1.0
            off = np.array([0.015 * sgn, float(rng.choice([-0.026, 0.026]))], dtype=np.float32)
            env.data.qpos[adr : adr + 2] = base_bin + off + rng.uniform(-0.008, 0.008, size=2).astype(np.float32)
            env.data.qpos[adr + 2] = 0.021

        remaining = [i for i in range(4) if i not in sorted_idxs]
        mode = float(rng.random())
        if mode < 0.35 and remaining:
            # Mid-air grasped object scene along lift/transport trajectories
            held_i = int(rng.choice(remaining))
            adr_h, _cls_h = env._obj_qpos_adrs[held_i]
            ee_tgt = np.array(
                [
                    float(rng.uniform(-0.23, 0.23)),
                    float(rng.uniform(-0.07, 0.16)),
                    float(rng.uniform(0.045, 0.165)),
                ],
                dtype=np.float32,
            )
            q_arm = analytic_ik(ee_tgt)
            env.data.qpos[0:4] = q_arm
            env.data.qpos[4:6] = 0.021
            mujoco.mj_forward(env.model, env.data)
            ee_now = env.get_ee_pos()
            env.data.qpos[adr_h : adr_h + 3] = ee_now + np.array([0.0, 0.0, 0.002], dtype=np.float32)
            env.data.qpos[adr_h + 3 : adr_h + 7] = [1.0, 0.0, 0.0, 0.0]
        elif mode < 0.78 and remaining:
            # Arm hovering or descending right near/over cluttered pile
            ref_i = int(rng.choice(remaining))
            adr_r, _ = env._obj_qpos_adrs[ref_i]
            obj_xy = env.data.qpos[adr_r : adr_r + 2].astype(np.float32)
            ee_tgt = np.array(
                [
                    float(obj_xy[0] + rng.uniform(-0.035, 0.035)),
                    float(obj_xy[1] + rng.uniform(-0.035, 0.035)),
                    float(rng.uniform(0.022, 0.155)),
                ],
                dtype=np.float32,
            )
            env.data.qpos[0:4] = analytic_ik(ee_tgt)
            env.data.qpos[4:6] = float(rng.choice([0.0, 0.020]))
        else:
            # Arm near home or over sorting bins
            ee_tgt = np.array(
                [
                    float(rng.choice([-0.21, 0.0, 0.21]) + rng.uniform(-0.03, 0.03)),
                    float(rng.uniform(-0.02, 0.15)),
                    float(rng.uniform(0.06, 0.16)),
                ],
                dtype=np.float32,
            )
            env.data.qpos[0:4] = analytic_ik(ee_tgt)
            env.data.qpos[4:6] = 0.0

        mujoco.mj_forward(env.model, env.data)
        hm = np.zeros((2, hm_hw, hm_hw), dtype=np.float32)
        unsorted_objs: list[tuple[int, np.ndarray]] = []
        for cls, pos in env.get_all_objects():
            if float(pos[2]) <= 0.0 or in_bin_resting(env, cls, pos):
                continue
            unsorted_objs.append((cls, pos))
            u, v = world_to_uv(env.model, env.data, pos, img_size=112)
            if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                blob = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2.0 * sigma2))
                hm[cls] = np.maximum(hm[cls], blob)

        ee_now = env.get_ee_pos()
        if unsorted_objs:
            left_cls, left_pos = min(unsorted_objs, key=lambda item: float(item[1][0]))
            aux = np.array(
                [
                    left_pos[0],
                    left_pos[1],
                    1.0 if left_cls == 0 else 0.0,
                    1.0 if left_cls == 1 else 0.0,
                    ee_now[0],
                    ee_now[1],
                    ee_now[2],
                ],
                dtype=np.float32,
            )
        else:
            aux = np.array([0.0, 0.0, 0.0, 0.0, ee_now[0], ee_now[1], ee_now[2]], dtype=np.float32)

        rgb = env.render()
        rgbs.append(rgb.transpose(2, 0, 1))
        hms.append(hm)
        aux_targets.append(aux)

    env.close()

    x_all = torch.from_numpy(np.stack(rgbs, axis=0))
    y_hm = torch.from_numpy(np.stack(hms, axis=0))
    y_aux = torch.from_numpy(np.stack(aux_targets, axis=0))

    split = int(0.9 * num_scenes)
    probe = nn.Sequential(
        nn.Linear(visual_encoder.feat_dim, 128),
        nn.SiLU(),
        nn.Linear(128, 7),
    ).to(device)
    visual_encoder.to(device).train()

    opt = torch.optim.AdamW(
        list(visual_encoder.conv.parameters()) + list(probe.parameters()),
        lr=2.2e-3,
        weight_decay=1e-4,
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    batch_size = 64
    val_hm_mse = 1.0
    for ep in range(1, epochs + 1):
        visual_encoder.train()
        probe.train()
        perm = torch.randperm(split)
        for s_idx in range(0, split, batch_size):
            b_idx = perm[s_idx : s_idx + batch_size]
            xb = x_all[b_idx].to(device=device, dtype=torch.float32) / 255.0
            hb = y_hm[b_idx].to(device=device)
            ab = y_aux[b_idx].to(device=device)

            pred_hm = torch.sigmoid(visual_encoder.forward_heatmap_logits(xb))
            pixel_w = 1.0 + 12.0 * hb
            loss_hm = ((pred_hm - hb) ** 2 * pixel_w).mean()

            feats = visual_encoder.extract_features(xb)
            pred_aux = probe(feats)
            loss_aux = F.smooth_l1_loss(pred_aux, ab)

            loss = loss_hm + 0.35 * loss_aux
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        sched.step()

        if ep % 8 == 0 or ep == epochs:
            visual_encoder.eval()
            probe.eval()
            with torch.inference_mode():
                xv = x_all[split:].to(device=device, dtype=torch.float32) / 255.0
                hv = y_hm[split:].to(device=device)
                av = y_aux[split:].to(device=device)
                pv = torch.sigmoid(visual_encoder.forward_heatmap_logits(xv))
                val_hm_mse = float(F.mse_loss(pv, hv).item())
                pa = probe(visual_encoder.extract_features(xv))
                xy_err_mm = float(torch.linalg.norm(pa[:, :2] - av[:, :2], dim=-1).mean().item() * 1000.0)
            print(
                f"  [Stage 1 Grounding] Epoch {ep:02d}/{epochs} | "
                f"val_hm_mse={val_hm_mse:.6f} | probe_xy_err={xy_err_mm:.2f}mm"
            )

    visual_encoder.conv.requires_grad_(False)
    visual_encoder.conv.eval()
    return val_hm_mse


@torch.inference_mode()
def encode_episode_frames(
    visual_encoder: SpatialVisualEncoder,
    frames_chw: np.ndarray,
    device: torch.device,
) -> np.ndarray:
    """Extract cached (T, feat_dim) descriptors with frozen BatchNorm in eval mode."""
    visual_encoder.eval()
    visual_encoder.conv.eval()
    out: list[np.ndarray] = []
    for i in range(0, len(frames_chw), 128):
        batch = torch.from_numpy(frames_chw[i : i + 128]).to(device=device)
        feats = visual_encoder.extract_features(batch)
        out.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(out, axis=0)


def make_trajectory_dict(
    obs_l: list[np.ndarray],
    act_l: list[np.ndarray],
    vis_feats: np.ndarray,
) -> dict[str, np.ndarray]:
    """Pack stationary-clock trajectory dict compatible with FastTensorTrajectoryDataset."""
    t_len = len(obs_l)
    return {
        "observations": np.asarray(obs_l, dtype=np.float32),
        "actions": np.asarray(act_l, dtype=np.float32),
        "rewards": np.ones(t_len, dtype=np.float32),
        "returns_to_go": np.full(t_len, 100.0, dtype=np.float32),
        "timesteps": np.zeros(t_len, dtype=np.int64),
        "vision_features": vis_feats.astype(np.float32),
    }


def collect_dart_trajectories(
    visual_encoder: SpatialVisualEncoder,
    device: torch.device,
    num_episodes: int = 220,
    seed: int = 1000,
) -> list[dict[str, np.ndarray]]:
    """Stage 2: Collect full 4/4 cluttered trajectories with DART corrective labels."""
    env = PickAndSortEnv(image_size=112, max_steps=600, render_rgb=True)
    rng = np.random.default_rng(seed)
    trajs: list[dict[str, np.ndarray]] = []
    attempts = 0

    while len(trajs) < num_episodes and attempts < num_episodes * 3:
        attempts += 1
        obs, info = env.reset(seed=seed + attempts)
        hold = 0
        obs_l: list[np.ndarray] = []
        act_l: list[np.ndarray] = []
        frm_l: list[np.ndarray] = []

        for _t in range(600):
            act_expert, hold_next = query_stateless_expert(env, hold)
            act_exec = act_expert.copy()
            if hold == 0 and float(rng.random()) < 0.28:
                noise = rng.normal(0.0, 0.085, size=3).astype(np.float32)
                act_exec[:3] = np.clip(act_exec[:3] + noise, -1.0, 1.0)
            hold = hold_next

            frm_l.append(info["rgb"].transpose(2, 0, 1))
            obs_l.append(obs)
            act_l.append(act_expert)

            obs, _rew, trunc, info = step_cartesian_on_5dof(env, act_exec)
            if info["is_success"] or trunc:
                break

        if info["sorted_count"] < 4:
            continue

        vis_feats = encode_episode_frames(
            visual_encoder, np.asarray(frm_l, dtype=np.uint8), device
        )
        trajs.append(make_trajectory_dict(obs_l, act_l, vis_feats))
        if len(trajs) % 40 == 0 or len(trajs) == num_episodes:
            print(
                f"  [Stage 2 DART] Collected {len(trajs)}/{num_episodes} 4/4 episodes "
                f"(attempts={attempts}, last_len={len(obs_l)})"
            )

    env.close()
    return trajs


def build_hdml_datasets(
    train_trajs: list[dict[str, np.ndarray]],
    val_trajs: list[dict[str, np.ndarray]],
    context_length: int = 64,
    chunk_size: int = 4,
    state_mean: np.ndarray | None = None,
    state_std: np.ndarray | None = None,
) -> tuple[FastTensorTrajectoryDataset, FastTensorTrajectoryDataset]:
    """Build GPU-ready sliding window datasets with zeroed action-echo inputs."""
    train_ds = FastTensorTrajectoryDataset(
        trajectories=train_trajs,
        context_length=context_length,
        chunk_size=chunk_size,
        scale_return=100.0,
        stride=6,
        state_mean=state_mean,
        state_std=state_std,
    )
    val_ds = FastTensorTrajectoryDataset(
        trajectories=val_trajs,
        context_length=context_length,
        chunk_size=chunk_size,
        scale_return=100.0,
        stride=6,
        state_mean=train_ds.state_mean,
        state_std=train_ds.state_std,
    )
    # Zero causal action-history inputs to prevent autoregressive inertia / copycatting
    train_ds.actions.zero_()
    val_ds.actions.zero_()
    return train_ds, val_ds


def collect_dagger_rollouts(
    model: HDMLModel,
    visual_encoder: SpatialVisualEncoder,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    device: torch.device,
    num_episodes: int,
    beta_expert: float,
    context_length: int,
    seed: int,
) -> tuple[list[dict[str, np.ndarray]], int, int]:
    """Stage 4: Roll out HDMLModel closed-loop and label visited states with stateless expert."""
    env = PickAndSortEnv(image_size=112, max_steps=560, render_rgb=True)
    rng = np.random.default_rng(seed)
    model.eval()
    visual_encoder.eval()
    visual_encoder.conv.eval()

    new_trajs: list[dict[str, np.ndarray]] = []
    full_succ = 0
    total_sorted = 0

    for ep in range(num_episodes):
        obs, info = env.reset(seed=seed + ep)
        hold = 0
        hx: torch.Tensor | None = None

        s_hist: deque[np.ndarray] = deque(maxlen=context_length)
        v_hist: deque[np.ndarray] = deque(maxlen=context_length)

        obs_l: list[np.ndarray] = []
        act_l: list[np.ndarray] = []
        vis_l: list[np.ndarray] = []

        for _t in range(560):
            act_expert, hold_next = query_stateless_expert(env, hold)
            rgb_t = torch.from_numpy(info["rgb"].transpose(2, 0, 1)).unsqueeze(0).to(device)
            with torch.inference_mode():
                v_feat = visual_encoder.extract_features(rgb_t).squeeze(0).cpu().numpy().astype(np.float32)

            norm_s = ((obs.astype(np.float32) - state_mean) / state_std).astype(np.float32)
            s_hist.append(norm_s)
            v_hist.append(v_feat)

            seq_len = len(s_hist)
            s_in = torch.from_numpy(np.stack(list(s_hist), axis=0)).unsqueeze(0).to(device)
            v_in = torch.from_numpy(np.stack(list(v_hist), axis=0)).unsqueeze(0).to(device)
            r_in = torch.ones((1, seq_len, 1), dtype=torch.float32, device=device)
            t_in = torch.zeros((1, seq_len), dtype=torch.long, device=device)

            act_pred_t, hx, _ = model.get_action(
                states=s_in,
                rtgs=r_in,
                actions=None,
                timesteps=t_in,
                visual_frames=v_in,
                hx=hx,
            )
            act_hdml = np.clip(act_pred_t.squeeze(0).cpu().numpy(), -1.0, 1.0)

            obs_l.append(obs)
            act_l.append(act_expert)
            vis_l.append(v_feat)

            use_exp = float(rng.random()) < beta_expert
            act_exec = act_expert if use_exp else act_hdml
            if use_exp:
                hold = hold_next
            else:
                objs_now = env.get_all_objects()
                ee_now = env.get_ee_pos()
                q_g = float(np.mean(env.data.qpos[4:6]))
                any_lifted = any(
                    float(p[2]) > 0.030 and not in_bin_resting(env, c, p)
                    for c, p in objs_now
                )
                near_pile = any(
                    float(p[2]) > 0.0
                    and not in_bin_resting(env, c, p)
                    and float(np.linalg.norm(p[:2] - ee_now[:2])) < 0.025
                    for c, p in objs_now
                )
                if any_lifted or act_exec[3] <= 0.0 or q_g >= 0.0295 or hold > 22:
                    hold = 0
                elif near_pile and float(ee_now[2]) < 0.042:
                    hold += 1
                elif hold >= 11:
                    hold += 1
                else:
                    hold = 0

            obs, _rew, trunc, info = step_cartesian_on_5dof(env, act_exec)
            if info["is_success"]:
                full_succ += 1
                break
            if trunc:
                break

        total_sorted += int(info["sorted_count"])
        new_trajs.append(make_trajectory_dict(obs_l, act_l, np.stack(vis_l, axis=0)))

    env.close()
    return new_trajs, full_succ, total_sorted


def overlay_hdml_attention(
    frame_256: np.ndarray,
    hm_2ch: np.ndarray,
    sorted_count: int,
    red_sorted: int,
    blue_sorted: int,
    ep_idx: int,
    draw_peak_box: bool = True,
) -> np.ndarray:
    """Draw live HDML SpatialVisualEncoder heatmap peak and HUD onto 256x256 camera frame."""
    canvas = frame_256.copy()
    h, w, _ = canvas.shape
    if draw_peak_box:
        peak_val = float(hm_2ch.max())
        if peak_val > 0.25:
            flat_idx = int(np.argmax(hm_2ch))
            hw = hm_2ch.shape[1] * hm_2ch.shape[2]
            cls_id = flat_idx // hw
            rem = flat_idx % hw
            row = rem // hm_2ch.shape[2]
            col = rem % hm_2ch.shape[2]
            cx = int((col / max(1, hm_2ch.shape[2] - 1)) * (w - 1))
            cy = int((row / max(1, hm_2ch.shape[1] - 1)) * (h - 1))
            box_col = (240, 65, 65) if cls_id == 0 else (65, 130, 250)
            cv2.rectangle(canvas, (cx - 13, cy - 13), (cx + 13, cy + 13), box_col, 2)

    cv2.rectangle(canvas, (0, 0), (w, 26), (18, 22, 28), -1)
    cv2.putText(
        canvas,
        f"HDML Ep {ep_idx + 1} | Sorted {sorted_count}/4 (R:{red_sorted} B:{blue_sorted})",
        (7, 18),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (240, 245, 250),
        1,
        cv2.LINE_AA,
    )
    return canvas


@torch.inference_mode()
def evaluate_hdml_end_to_end(
    model: HDMLModel,
    state_mean: np.ndarray,
    state_std: np.ndarray,
    device: torch.device,
    eval_episodes: int = 20,
    video_episodes: int = 3,
    context_length: int = 64,
    seed: int = 9000,
) -> dict[str, float]:
    """Stage 5: Genuine end-to-end closed-loop evaluation from raw (1, T, 3, 112, 112) RGB."""
    env = PickAndSortEnv(image_size=112, max_steps=660, render_rgb=True)
    hi_renderer = mujoco.Renderer(env.model, height=256, width=256) if video_episodes > 0 else None
    visual_encoder = cast(SpatialVisualEncoder, model.fusion.visual_encoder)
    model.eval()
    visual_encoder.eval()
    visual_encoder.conv.eval()

    full_succ = 0
    total_sorted = 0
    red_total = 0
    blue_total = 0
    succ_steps: list[int] = []

    cam_frames: list[np.ndarray] = []
    slide_frames: list[np.ndarray] = []
    recorded_full_eps = 0

    for ep in range(eval_episodes):
        obs, info = env.reset(seed=seed + ep)
        hx: torch.Tensor | None = None
        s_hist: deque[np.ndarray] = deque(maxlen=context_length)
        f_hist: deque[np.ndarray] = deque(maxlen=context_length)

        ep_cam_buf: list[np.ndarray] = []
        ep_slide_buf: list[np.ndarray] = []
        want_video = recorded_full_eps < video_episodes

        steps_taken = 0
        for t in range(660):
            steps_taken = t + 1
            rgb_112 = info["rgb"]
            norm_s = ((obs.astype(np.float32) - state_mean) / state_std).astype(np.float32)
            s_hist.append(norm_s)
            f_hist.append(rgb_112.transpose(2, 0, 1))

            seq_len = len(s_hist)
            s_in = torch.from_numpy(np.stack(list(s_hist), axis=0)).unsqueeze(0).to(device)
            # Pass raw 5D uint8/float RGB frames directly into HDMLModel.get_action!
            vis_raw = torch.from_numpy(np.stack(list(f_hist), axis=0)).unsqueeze(0).to(device)
            r_in = torch.ones((1, seq_len, 1), dtype=torch.float32, device=device)
            t_in = torch.zeros((1, seq_len), dtype=torch.long, device=device)

            act_pred_t, hx, _ = model.get_action(
                states=s_in,
                rtgs=r_in,
                actions=None,
                timesteps=t_in,
                visual_frames=vis_raw,
                hx=hx,
            )
            act_4d = np.clip(act_pred_t.squeeze(0).cpu().numpy(), -1.0, 1.0)

            if want_video and hi_renderer is not None:
                hi_renderer.update_scene(env.data, camera="overhead_cam")
                hi_rgb = hi_renderer.render().copy()
                cur_rgb_t = vis_raw[:, -1].float() / 255.0
                hm_np = torch.sigmoid(visual_encoder.forward_heatmap_logits(cur_rgb_t)).squeeze(0).cpu().numpy()
                ep_cam_buf.append(
                    overlay_hdml_attention(
                        hi_rgb,
                        hm_np,
                        int(info["sorted_count"]),
                        int(info["red_sorted"]),
                        int(info["blue_sorted"]),
                        ep,
                        draw_peak_box=False,
                    )
                )
                if t % 2 == 0:
                    ep_slide_buf.append(
                        overlay_hdml_attention(
                            hi_rgb,
                            hm_np,
                            int(info["sorted_count"]),
                            int(info["red_sorted"]),
                            int(info["blue_sorted"]),
                            ep,
                            draw_peak_box=True,
                        )
                    )

            obs, _rew, trunc, info = step_cartesian_on_5dof(env, act_4d)
            if info["is_success"]:
                full_succ += 1
                succ_steps.append(steps_taken)
                if want_video and hi_renderer is not None:
                    hi_renderer.update_scene(env.data, camera="overhead_cam")
                    hi_rgb = hi_renderer.render().copy()
                    done_hm = np.zeros((2, 56, 56), dtype=np.float32)
                    final_cam = overlay_hdml_attention(hi_rgb, done_hm, 4, 2, 2, ep, draw_peak_box=False)
                    final_slide = overlay_hdml_attention(hi_rgb, done_hm, 4, 2, 2, ep, draw_peak_box=True)
                    for _ in range(18):
                        ep_cam_buf.append(final_cam)
                    for _ in range(12):
                        ep_slide_buf.append(final_slide)
                break
            if trunc:
                break

        sc = int(info["sorted_count"])
        rc = int(info["red_sorted"])
        bc = int(info["blue_sorted"])
        total_sorted += sc
        red_total += rc
        blue_total += bc
        print(
            f"  [Eval Ep {ep + 1:02d}/{eval_episodes}] sorted={sc}/4 "
            f"(red={rc}/2, blue={bc}/2) | steps={steps_taken} | success={info['is_success']}"
        )

        if want_video and (info["is_success"] or (eval_episodes - ep) <= (video_episodes - recorded_full_eps)):
            if recorded_full_eps < video_episodes:
                cam_frames.extend(ep_cam_buf)
                if recorded_full_eps < 2:
                    slide_frames.extend(ep_slide_buf)
                recorded_full_eps += 1

    if hi_renderer is not None:
        hi_renderer.close()
    env.close()

    vid_dir = Path("videos")
    vid_dir.mkdir(parents=True, exist_ok=True)
    if cam_frames:
        cam_path = vid_dir / "pick_sort_dinov2_cam.mp4"
        imageio.mimsave(str(cam_path), cast(Any, cam_frames), fps=30)
        print(f"Saved full-speed HDML camera video -> {cam_path} ({len(cam_frames)} frames)")
    if slide_frames:
        slide_path = vid_dir / "hdml_cluttered_slide.mp4"
        imageio.mimsave(str(slide_path), cast(Any, slide_frames), fps=36)
        print(f"Saved fast slide HDML camera video -> {slide_path} ({len(slide_frames)} frames)")

    return {
        "episode_success_rate": full_succ / max(1, eval_episodes),
        "object_sort_rate": total_sorted / max(1, eval_episodes * 4),
        "red_sort_rate": red_total / max(1, eval_episodes * 2),
        "blue_sort_rate": blue_total / max(1, eval_episodes * 2),
        "mean_success_steps": float(np.mean(succ_steps)) if succ_steps else 0.0,
    }


def run_trainer_stage(
    model: HDMLModel,
    train_ds: FastTensorTrajectoryDataset,
    val_ds: FastTensorTrajectoryDataset,
    epochs: int,
    lr: float,
    output_dir: str,
    device: torch.device,
) -> float:
    """Train or fine-tune HDMLModel via HDMLTrainer and reload best validation weights."""
    visual_encoder = cast(SpatialVisualEncoder, model.fusion.visual_encoder)
    visual_encoder.conv.requires_grad_(False)
    visual_encoder.conv.eval()

    cfg = TrainingConfig(
        batch_size=128,
        learning_rate=lr,
        weight_decay=1e-4,
        max_epochs=epochs,
        warmup_steps=80,
        context_length=train_ds.context_length,
        use_amp=True,
        amp_dtype="bfloat16",
        compile_cfc=False,
        action_weight=2.0,
        flow_weight=1.0,
        q_weight=0.15,
        reg_loss_weight=0.1,
        pave_weight=0.0,
        grad_caps_weight=0.02,
        dynamics_weight=0.25,
        subgoal_loss_weight=0.25,
        use_advantage_weighting=False,
        output_dir=output_dir,
        log_dir=f"{output_dir}/logs",
        use_tensorboard=False,
        use_wandb=False,
        best_metric="val_action_loss",
        gpu_dataset_max_gb=5.5,
    )
    trainer = HDMLTrainer(
        model=model,
        train_dataset=train_ds,
        val_dataset=val_ds,
        config=cfg,
        device=device,
    )
    for ep in range(epochs):
        t_m = trainer.train_epoch(ep)
        visual_encoder.conv.eval()
        v_m = trainer.evaluate() if trainer.val_loader is not None else {}
        val_act = float(v_m.get("val_action_loss", t_m["train_action_loss"]))
        if val_act < trainer.best_loss:
            trainer.best_loss = val_act
            torch.save(
                {"model_state_dict": model.state_dict(), "best_val_action_loss": val_act},
                Path(output_dir) / "stage_best.pt",
            )
        if (ep + 1) % 6 == 0 or (ep + 1) == epochs:
            print(
                f"    Epoch {ep + 1:02d}/{epochs} | "
                f"train_act={t_m['train_action_loss']:.4f} flow={t_m['train_flow_loss']:.4f} | "
                f"val_act={val_act:.4f}"
            )

    best_ckpt = Path(output_dir) / "stage_best.pt"
    if best_ckpt.exists():
        ckpt = torch.load(best_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["model_state_dict"])
    visual_encoder.conv.eval()
    return float(trainer.best_loss)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ground-scenes", type=int, default=2000)
    parser.add_argument("--bc-episodes", type=int, default=220)
    parser.add_argument("--bc-epochs", type=int, default=36)
    parser.add_argument("--dagger-rounds", type=int, default=2)
    parser.add_argument("--dagger-episodes", type=int, default=45)
    parser.add_argument("--dagger-epochs", type=int, default=18)
    parser.add_argument("--eval-episodes", type=int, default=20)
    parser.add_argument("--video-episodes", type=int, default=3)
    parser.add_argument("--context-length", type=int, default=64)
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    np.random.seed(42)

    model = HDMLModel(
        prop_dim=13,
        action_dim=4,
        d_model=192,
        d_state=16,
        num_mamba_layers=3,
        d_subgoal=13,
        cfc_units=48,
        cfc_backbone_units=96,
        use_visual=True,
        visual_channels=3,
        visual_image_size=112,
        visual_encoder_type="spatial",
        dropout=0.05,
        chunk_size=4,
        action_policy="flow",
        use_cfc=True,
        use_critic=True,
        num_flow_steps=4,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Initialized genuine HDMLModel on {device} ({n_params:,} parameters)")

    visual_encoder = cast(SpatialVisualEncoder, model.fusion.visual_encoder)
    print(f"\n[Stage 1/5] Grounding SpatialVisualEncoder on {args.ground_scenes} cluttered scenes...")
    val_hm_mse = ground_spatial_visual_encoder(
        visual_encoder=visual_encoder,
        device=device,
        num_scenes=args.ground_scenes,
        epochs=32,
    )

    print(f"\n[Stage 2/5] Collecting {args.bc_episodes} DART cluttered 4/4 trajectories...")
    trajs = collect_dart_trajectories(
        visual_encoder=visual_encoder,
        device=device,
        num_episodes=args.bc_episodes,
    )
    val_count = max(12, int(0.12 * len(trajs)))
    train_trajs = trajs[:-val_count]
    val_trajs = trajs[-val_count:]

    train_ds, val_ds = build_hdml_datasets(
        train_trajs=train_trajs,
        val_trajs=val_trajs,
        context_length=args.context_length,
        chunk_size=4,
    )
    state_mean = train_ds.state_mean.copy()
    state_std = train_ds.state_std.copy()

    out_dir = "checkpoints/hdml_cluttered"
    print(
        f"\n[Stage 3/5] Training HDMLModel on {len(train_ds)} windows "
        f"(val={len(val_ds)}, K={args.context_length})..."
    )
    best_val = run_trainer_stage(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=args.bc_epochs,
        lr=6e-4,
        output_dir=out_dir,
        device=device,
    )
    print("  [Closed-Loop Val Check after Stage 3 (12 held-out episodes)]")
    cl_val = evaluate_hdml_end_to_end(
        model=model,
        state_mean=state_mean,
        state_std=state_std,
        device=device,
        eval_episodes=12,
        video_episodes=0,
        context_length=args.context_length,
        seed=8500,
    )
    best_cl_score = cl_val["episode_success_rate"] * 2.0 + cl_val["object_sort_rate"]
    best_cl_ckpt = Path(out_dir) / "best_closed_loop.pt"
    torch.save({"model_state_dict": model.state_dict()}, best_cl_ckpt)
    print(
        f"  -> Stage 3 Closed-Loop Val: 4/4={cl_val['episode_success_rate'] * 100.0:.1f}%, "
        f"objs={cl_val['object_sort_rate'] * 100.0:.1f}%"
    )

    betas = [0.25, 0.0, 0.0]
    for r_idx in range(args.dagger_rounds):
        beta = betas[min(r_idx, len(betas) - 1)]
        print(
            f"\n[Stage 4/5 - DAgger Round {r_idx + 1}/{args.dagger_rounds}] "
            f"Collecting {args.dagger_episodes} closed-loop rollouts (beta={beta:.2f})..."
        )
        new_trajs, d_succ, d_sorted = collect_dagger_rollouts(
            model=model,
            visual_encoder=visual_encoder,
            state_mean=state_mean,
            state_std=state_std,
            device=device,
            num_episodes=args.dagger_episodes,
            beta_expert=beta,
            context_length=args.context_length,
            seed=5000 + r_idx * 500,
        )
        print(
            f"  DAgger rollout stats before update: full_4_4={d_succ}/{args.dagger_episodes} "
            f"({100.0 * d_succ / max(1, args.dagger_episodes):.1f}%), "
            f"objects={d_sorted}/{args.dagger_episodes * 4}"
        )
        v_add = max(4, int(0.12 * len(new_trajs)))
        train_trajs.extend(new_trajs[:-v_add])
        val_trajs.extend(new_trajs[-v_add:])
        train_ds, val_ds = build_hdml_datasets(
            train_trajs=train_trajs,
            val_trajs=val_trajs,
            context_length=args.context_length,
            chunk_size=4,
            state_mean=state_mean,
            state_std=state_std,
        )
        best_val = run_trainer_stage(
            model=model,
            train_ds=train_ds,
            val_ds=val_ds,
            epochs=args.dagger_epochs,
            lr=3e-4 if r_idx == 0 else 2e-4,
            output_dir=out_dir,
            device=device,
        )
        print(f"  [Closed-Loop Val Check after DAgger Round {r_idx + 1} (12 held-out episodes)]")
        cl_val = evaluate_hdml_end_to_end(
            model=model,
            state_mean=state_mean,
            state_std=state_std,
            device=device,
            eval_episodes=12,
            video_episodes=0,
            context_length=args.context_length,
            seed=8500,
        )
        score = cl_val["episode_success_rate"] * 2.0 + cl_val["object_sort_rate"]
        print(
            f"  -> DAgger R{r_idx + 1} Closed-Loop Val: 4/4={cl_val['episode_success_rate'] * 100.0:.1f}%, "
            f"objs={cl_val['object_sort_rate'] * 100.0:.1f}%"
        )
        if score >= best_cl_score:
            best_cl_score = score
            torch.save({"model_state_dict": model.state_dict()}, best_cl_ckpt)

    if best_cl_ckpt.exists():
        best_state = torch.load(best_cl_ckpt, map_location=device, weights_only=True)
        model.load_state_dict(best_state["model_state_dict"])

    final_ckpt = Path(out_dir) / "best_model.pt"
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "state_mean": state_mean,
            "state_std": state_std,
            "val_hm_mse": val_hm_mse,
            "best_val_action_loss": best_val,
            "context_length": args.context_length,
        },
        final_ckpt,
    )
    print(f"\nSaved final HDMLModel checkpoint -> {final_ckpt}")

    print(
        f"\n[Stage 5/5] Evaluating end-to-end HDMLModel on {args.eval_episodes} "
        f"unseen cluttered episodes (raw 112x112 RGB)..."
    )
    metrics = evaluate_hdml_end_to_end(
        model=model,
        state_mean=state_mean,
        state_std=state_std,
        device=device,
        eval_episodes=args.eval_episodes,
        video_episodes=args.video_episodes,
        context_length=args.context_length,
    )
    elapsed = time.time() - t_start
    print(
        f"\n=== FINAL HDML END-TO-END SUMMARY ({elapsed:.1f}s) ===\n"
        f"Episode 4/4 Success Rate : {metrics['episode_success_rate'] * 100.0:.1f}%\n"
        f"Object Sort Rate         : {metrics['object_sort_rate'] * 100.0:.1f}% "
        f"(Red: {metrics['red_sort_rate'] * 100.0:.1f}%, Blue: {metrics['blue_sort_rate'] * 100.0:.1f}%)\n"
        f"Mean 4/4 Episode Steps   : {metrics['mean_success_steps']:.1f}"
    )


if __name__ == "__main__":
    main()
