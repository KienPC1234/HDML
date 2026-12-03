#!/usr/bin/env python3
"""DAgger (Dataset Aggregation) for 5-DoF Multi-Object Pick-and-Sort.

Runs the current HDML + DINOv2 policy closed-loop in MuJoCo, queries the
stateless analytic-IK expert at every visited state for recovery labels,
merges the new trajectories with the existing dataset, and fine-tunes.
"""
from __future__ import annotations

import argparse
import numpy as np
import torch
from transformers import AutoModel

from hdml.data.collector import TrajectoryCollector
from hdml.data.dataset import FastTensorTrajectoryDataset, discount_cumsum
from hdml.evaluation.pick_sort_env import PickAndSortEnv
from hdml.models.fusion import extract_dinov2_spatial_features
from hdml.models.hdml_model import HDMLModel
from hdml.training.trainer import HDMLTrainer
from hdml.utils.config import HDMLConfig
from scripts.collect_pick_sort import analytic_ik, encode_frames


def stateless_expert_action(env: PickAndSortEnv) -> np.ndarray:
    """Compute corrective 5-DoF expert action from any visited state."""
    objs = env.get_all_objects()
    ee = env.get_ee_pos()

    # 1. Check if an unsorted object is currently held/lifted by the gripper
    held_idx: int | None = None
    for i, (cls, p) in enumerate(objs):
        bin_xy = env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY
        if p[2] > 0.045 and np.linalg.norm(p - ee) < 0.055 and np.linalg.norm(p[:2] - bin_xy) >= 0.095:
            held_idx = i
            break

    if held_idx is not None:
        cls, _pos = objs[held_idx]
        base_bin = env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY
        bin_xy = base_bin + np.array([-0.032 if (held_idx % 2 == 0) else 0.032, 0.0], np.float32)
        if np.linalg.norm(ee[:2] - bin_xy) >= 0.030:
            tgt = np.array([bin_xy[0], bin_xy[1], 0.16], np.float32)
            grip = 1.0
        elif ee[2] > 0.075:
            tgt = np.array([bin_xy[0], bin_xy[1], 0.065], np.float32)
            grip = 1.0
        else:
            tgt = np.array([bin_xy[0], bin_xy[1], 0.14], np.float32)
            grip = -1.0
    else:
        unsorted = [
            i
            for i, (cls, p) in enumerate(objs)
            if p[2] > 0.0 and np.linalg.norm(p[:2] - (env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY)) >= 0.095
        ]
        if not unsorted:
            tgt = np.array([0.0, 0.0, 0.16], np.float32)
            grip = -1.0
        else:
            target_idx = min(unsorted, key=lambda idx: float(np.linalg.norm(objs[idx][1][:2] - ee[:2])))
            _cls, pos = objs[target_idx]
            if np.linalg.norm(ee[:2] - pos[:2]) >= 0.015:
                tgt = np.array([pos[0], pos[1], 0.14], np.float32)
                grip = -1.0
            elif ee[2] > 0.028:
                tgt = np.array([pos[0], pos[1], 0.020], np.float32)
                grip = -1.0
            elif env.data.qpos[4] < 0.008:
                tgt = np.array([pos[0], pos[1], 0.020], np.float32)
                grip = 1.0
            else:
                tgt = np.array([pos[0], pos[1], 0.16], np.float32)
                grip = 1.0

    q_des = analytic_ik(tgt)
    dq = np.clip((q_des - env._target_q) / 0.06, -1.0, 1.0)
    return np.append(dq, np.float32(grip)).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pick_sort_dinov2.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/pick_sort_dinov2/best_model.pt")
    parser.add_argument("--dataset", type=str, default="data/pick_sort_dinov2.npz")
    parser.add_argument("--dagger-episodes", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=18)
    parser.add_argument("--beta-expert", type=float, default=0.35, help="Prob of mixing expert action during DAgger")
    parser.add_argument("--seed", type=int, default=5000)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = HDMLConfig.from_yaml(args.config)
    ck = torch.load(args.checkpoint, map_location=device, weights_only=False)

    model = HDMLModel.from_config(cfg.model).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    model.deterministic = True

    state_mean = np.asarray(ck["state_mean"], dtype=np.float32)
    state_std = np.asarray(ck["state_std"], dtype=np.float32)

    dinov2 = AutoModel.from_pretrained(cfg.model.dinov2_model_name).to(device).eval()
    img_mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    img_std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    env = PickAndSortEnv(image_size=224, max_steps=420, render_rgb=True)
    ctx_len = cfg.training.context_length
    target_rtg = cfg.env.target_return / cfg.env.scale_return
    rng = np.random.default_rng(args.seed)

    new_trajs: list[dict[str, np.ndarray]] = []
    for ep in range(args.dagger_episodes):
        obs, info = env.reset(seed=args.seed + ep)
        state_hist, act_hist, vis_hist, rtg_hist, t_hist = [], [], [], [], []
        obs_list, exp_act_list, rew_list, rgb_list = [], [], [], []
        cfc_hx = None
        cur_rtg = target_rtg

        for t in range(420):
            rgb = info["rgb"]
            img_t = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            img_t = (img_t - img_mean) / img_std
            vis_feat = extract_dinov2_spatial_features(dinov2, img_t).squeeze(0)

            state_hist.append((obs - state_mean) / state_std)
            vis_hist.append(vis_feat)
            rtg_hist.append(cur_rtg)
            t_hist.append(t)
            if t == 0:
                act_hist.append(np.zeros(cfg.model.action_dim, dtype=np.float32))

            s_win = torch.from_numpy(np.stack(state_hist[-ctx_len:], axis=0)).unsqueeze(0).to(device)
            v_win = torch.stack(vis_hist[-ctx_len:], dim=0).unsqueeze(0)
            a_win = torch.from_numpy(np.stack(act_hist[-ctx_len:], axis=0)).unsqueeze(0).to(device)
            r_win = torch.tensor(rtg_hist[-ctx_len:], dtype=torch.float32, device=device).view(1, -1, 1)
            t_win = torch.tensor(t_hist[-ctx_len:], dtype=torch.int64, device=device).unsqueeze(0)

            with torch.inference_mode():
                act_t, cfc_hx, _sub = model.get_action(
                    states=s_win, rtgs=r_win, actions=a_win, timesteps=t_win, visual_frames=v_win, hx=cfc_hx
                )
            pol_act = np.clip(act_t.squeeze(0).cpu().numpy().astype(np.float32), -1.0, 1.0)
            exp_act = stateless_expert_action(env)

            exec_act = exp_act if rng.random() < args.beta_expert else pol_act
            rgb_list.append(rgb)
            obs_list.append(obs)
            exp_act_list.append(exp_act)

            obs, rew, _term, _trunc, info = env.step(exec_act)
            act_hist.append(exec_act)
            rew_list.append(rew)
            cur_rtg = cur_rtg - (rew / cfg.env.scale_return)
            if info["is_success"]:
                break

        rews = np.asarray(rew_list, dtype=np.float32)
        rtgs = discount_cumsum(rews, gamma=0.99).astype(np.float32)
        vis_feats = encode_frames(dinov2, rgb_list, device)
        new_trajs.append({
            "observations": np.asarray(obs_list, dtype=np.float32),
            "actions": np.asarray(exp_act_list, dtype=np.float32),
            "rewards": rews,
            "returns_to_go": rtgs,
            "dones": np.zeros(len(rews), dtype=bool),
            "timesteps": np.arange(len(rews), dtype=np.int64),
            "total_return": np.array(float(rews.sum()), dtype=np.float32),
            "vision_features": vis_feats,
        })
        new_trajs[-1]["dones"][-1] = True
        if (ep + 1) % 10 == 0:
            print(f"DAgger rollout {ep + 1}/{args.dagger_episodes}: sorted={info['sorted_count']}/4")

    env.close()

    base_trajs = TrajectoryCollector.load_dataset(args.dataset)
    all_trajs = base_trajs + new_trajs
    print(f"Aggregated dataset: {len(base_trajs)} base + {len(new_trajs)} DAgger = {len(all_trajs)} trajectories")

    save_dict: dict[str, np.ndarray] = {"num_trajectories": np.array(len(all_trajs), dtype=np.int64)}
    for idx, tr in enumerate(all_trajs):
        for k, v in tr.items():
            save_dict[f"traj_{idx}_{k}"] = np.asarray(v)
    np.savez_compressed(args.dataset, **save_dict)

    # Fine-tune model on aggregated dataset
    rng_split = np.random.default_rng(cfg.training.seed)
    perm = rng_split.permutation(len(all_trajs))
    split_idx = max(1, int(len(all_trajs) * 0.88))
    train_trajs = [all_trajs[i] for i in perm[:split_idx]]
    val_trajs = [all_trajs[i] for i in perm[split_idx:]]

    train_ds = FastTensorTrajectoryDataset(
        trajectories=train_trajs,
        context_length=cfg.training.context_length,
        chunk_size=cfg.model.chunk_size,
        scale_return=cfg.env.scale_return,
        gamma=cfg.training.gamma,
    )
    val_ds = FastTensorTrajectoryDataset(
        trajectories=val_trajs,
        context_length=cfg.training.context_length,
        chunk_size=cfg.model.chunk_size,
        scale_return=cfg.env.scale_return,
        state_mean=train_ds.state_mean,
        state_std=train_ds.state_std,
        gamma=cfg.training.gamma,
    )
    cfg.training.max_epochs = args.epochs
    cfg.training.learning_rate = 1.5e-4
    model.train()
    trainer = HDMLTrainer(model=model, config=cfg.training, train_dataset=train_ds, val_dataset=val_ds, device=device)
    trainer.train()
    print(f"DAgger fine-tune complete. Best val_action_loss={trainer.best_loss:.4f}")


if __name__ == "__main__":
    main()
