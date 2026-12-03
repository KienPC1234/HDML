#!/usr/bin/env python3
"""Collect MuJoCo 5-DoF Articulated Arm 4-Object Pick-and-Sort trajectories with DINOv2-small features."""
from __future__ import annotations

import argparse
import math
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel

from hdml.data.dataset import discount_cumsum
from hdml.evaluation.pick_sort_env import PickAndSortEnv
from hdml.models.fusion import extract_dinov2_spatial_features


def analytic_ik(tgt_pos: np.ndarray) -> np.ndarray:
    """Closed-form IK for the 4-DoF articulated arm keeping the gripper vertical."""
    x, y, z = float(tgt_pos[0]), float(tgt_pos[1]), float(tgt_pos[2])
    dy = y - (-0.27)
    r = math.hypot(x, dy)
    q_base = math.atan2(-x, dy)

    l1 = math.hypot(0.26, 0.22)
    l2 = math.hypot(0.22, 0.14)
    a1 = math.atan2(0.22, 0.26)
    a2 = math.atan2(-0.14, 0.22)

    wz = (z + 0.086) - 0.16
    d = min(l1 + l2 - 0.01, max(0.08, math.hypot(r, wz)))
    cos_b = float(np.clip((l1 * l1 + l2 * l2 - d * d) / (2 * l1 * l2), -1.0, 1.0))
    cos_g = float(np.clip((l1 * l1 + d * d - l2 * l2) / (2 * l1 * d), -1.0, 1.0))
    phi = math.atan2(wz, r)
    theta1 = phi + math.acos(cos_g)
    theta2 = theta1 - (math.pi - math.acos(cos_b))
    q_sh = theta1 - a1
    q_el = (theta2 - a2) - q_sh
    q_wr = -(q_sh + q_el)
    return np.array([q_base, q_sh, q_el, q_wr], dtype=np.float32)


def encode_frames(backbone: torch.nn.Module, frames: list[np.ndarray], device: torch.device) -> np.ndarray:
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    arr = np.stack(frames, axis=0)
    chunks: list[np.ndarray] = []
    for i in range(0, len(arr), 64):
        t = torch.from_numpy(arr[i : i + 64]).to(device=device, dtype=torch.float32).permute(0, 3, 1, 2) / 255.0
        t = (t - mean) / std
        feats = extract_dinov2_spatial_features(backbone, t)
        chunks.append(feats.cpu().numpy().astype(np.float32))
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--output", type=str, default="data/pick_sort_dinov2.npz")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    backbone = AutoModel.from_pretrained("facebook/dinov2-small").to(device).eval()
    env = PickAndSortEnv(image_size=224, max_steps=420, render_rgb=True)

    save_dict: dict[str, np.ndarray] = {}
    ep_kept = 0
    attempts = 0
    while ep_kept < args.episodes and attempts < args.episodes * 5:
        attempts += 1
        obs, info = env.reset(seed=args.seed + attempts)
        obj_idx = -1
        phase = 0
        hold = 0

        obs_list, act_list, rew_list, rgb_list = [], [], [], []
        done_flag = False
        for _t in range(420):
            objs = env.get_all_objects()
            ee = env.get_ee_pos()
            unsorted_set = {
                i
                for i, (cls, p) in enumerate(objs)
                if p[2] > 0.0
                and np.linalg.norm(p[:2] - (env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY)) >= 0.095
            }
            if not unsorted_set:
                done_flag = info["sorted_count"] == 4
                break
            if obj_idx not in unsorted_set:
                # Deterministic spatial rule: pick nearest unsorted object to gripper
                obj_idx = min(
                    unsorted_set,
                    key=lambda idx: float(np.linalg.norm(objs[idx][1][:2] - ee[:2])),
                )
                phase = 0

            cls, pos = objs[obj_idx]
            base_bin = env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY
            bin_xy = base_bin + np.array([-0.032 if (obj_idx % 2 == 0) else 0.032, 0.0], np.float32)
            ee = env.get_ee_pos()
            grip = -1.0

            if phase == 0:
                tgt = np.array([pos[0], pos[1], 0.14], np.float32)
                if np.linalg.norm(ee[:2] - pos[:2]) < 0.008 and abs(ee[2] - 0.14) < 0.015:
                    phase = 1
            elif phase == 1:
                tgt = np.array([pos[0], pos[1], 0.020], np.float32)
                if np.linalg.norm(ee - tgt) < 0.014:
                    phase = 2
                    hold = 0
            elif phase == 2:
                tgt = np.array([pos[0], pos[1], 0.020], np.float32)
                grip = 1.0
                hold += 1
                if hold >= 4:
                    phase = 3
            elif phase == 3:
                tgt = np.array([pos[0], pos[1], 0.16], np.float32)
                grip = 1.0
                if ee[2] > 0.13:
                    phase = 4 if pos[2] > 0.05 else 0
            elif phase == 4:
                tgt = np.array([bin_xy[0], bin_xy[1], 0.16], np.float32)
                grip = 1.0
                if pos[2] < 0.05:
                    phase = 0
                elif np.linalg.norm(ee[:2] - bin_xy) < 0.025:
                    phase = 5
            elif phase == 5:
                tgt = np.array([bin_xy[0], bin_xy[1], 0.065], np.float32)
                grip = 1.0
                if ee[2] < 0.08:
                    phase = 6
                    hold = 0
            else:
                tgt = np.array([bin_xy[0], bin_xy[1], 0.15], np.float32)
                grip = -1.0
                hold += 1
                if ee[2] > 0.12 and hold >= 2:
                    phase = 0

            q_des = analytic_ik(tgt)
            dq = np.clip((q_des - env._target_q) / 0.06, -1.0, 1.0)
            act = np.append(dq, np.float32(grip)).astype(np.float32)

            rgb_list.append(info["rgb"])
            obs_list.append(obs)
            act_list.append(act)

            obs, rew, _term, _trunc, info = env.step(act)
            rew_list.append(rew)
            if info["is_success"]:
                done_flag = True
                break

        if not done_flag and info["sorted_count"] < 3:
            continue

        rews = np.asarray(rew_list, dtype=np.float32)
        rtgs = discount_cumsum(rews, gamma=0.99).astype(np.float32)
        vis_feats = encode_frames(backbone, rgb_list, device)

        save_dict[f"traj_{ep_kept}_observations"] = np.asarray(obs_list, dtype=np.float32)
        save_dict[f"traj_{ep_kept}_actions"] = np.asarray(act_list, dtype=np.float32)
        save_dict[f"traj_{ep_kept}_rewards"] = rews
        save_dict[f"traj_{ep_kept}_returns_to_go"] = rtgs
        save_dict[f"traj_{ep_kept}_dones"] = np.zeros(len(rews), dtype=bool)
        save_dict[f"traj_{ep_kept}_dones"][-1] = True
        save_dict[f"traj_{ep_kept}_timesteps"] = np.arange(len(rews), dtype=np.int64)
        save_dict[f"traj_{ep_kept}_total_return"] = np.array(float(rews.sum()), dtype=np.float32)
        save_dict[f"traj_{ep_kept}_vision_features"] = vis_feats
        ep_kept += 1
        if ep_kept % 20 == 0:
            print(f"Collected {ep_kept}/{args.episodes} (attempts={attempts}, len={len(rews)}, return={rews.sum():.1f})")

    env.close()
    save_dict["num_trajectories"] = np.array(ep_kept, dtype=np.int64)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **save_dict)
    print(f"Saved {ep_kept} trajectories to {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MB)")


if __name__ == "__main__":
    main()
