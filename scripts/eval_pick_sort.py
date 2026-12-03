#!/usr/bin/env python3
"""Closed-loop visuomotor evaluation of 5-DoF HDML + DINOv2 on Multi-Object Pick-and-Sort."""
from __future__ import annotations

import argparse
import time
import numpy as np
import torch
from transformers import AutoModel

from hdml.evaluation.pick_sort_env import PickAndSortEnv
from hdml.models.fusion import extract_dinov2_spatial_features
from hdml.models.hdml_model import HDMLModel
from hdml.utils.config import HDMLConfig


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pick_sort_dinov2.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/pick_sort_dinov2/best_model.pt")
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--seed", type=int, default=3000)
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

    total_sorted = 0
    red_sorted = 0
    blue_sorted = 0
    full_clear = 0
    latencies: list[float] = []

    for ep in range(args.episodes):
        obs, info = env.reset(seed=args.seed + ep)
        state_hist: list[np.ndarray] = []
        act_hist: list[np.ndarray] = []
        vis_hist: list[torch.Tensor] = []
        rtg_hist: list[float] = []
        t_hist: list[int] = []
        cfc_hx = None
        cur_rtg = target_rtg
        prev_arm_act = np.zeros(4, dtype=np.float32)

        for t in range(420):
            t0 = time.perf_counter()
            rgb = info["rgb"]
            img_t = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
            img_t = (img_t - img_mean) / img_std
            vis_feat = extract_dinov2_spatial_features(dinov2, img_t).squeeze(0)

            norm_obs = (obs - state_mean) / state_std
            state_hist.append(norm_obs)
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
                    states=s_win,
                    rtgs=r_win,
                    actions=a_win,
                    timesteps=t_win,
                    visual_frames=v_win,
                    hx=cfc_hx,
                )
            act = np.clip(act_t.squeeze(0).cpu().numpy().astype(np.float32), -1.0, 1.0)
            act[:4] = 0.7 * act[:4] + 0.3 * prev_arm_act
            prev_arm_act = act[:4].copy()
            latencies.append((time.perf_counter() - t0) * 1000.0)

            obs, rew, _term, _trunc, info = env.step(act)
            act_hist.append(act)
            cur_rtg = cur_rtg - (rew / cfg.env.scale_return)
            if info["is_success"]:
                break

        total_sorted += int(info["sorted_count"])
        red_sorted += int(info["red_sorted"])
        blue_sorted += int(info["blue_sorted"])
        if info["is_success"]:
            full_clear += 1
        print(
            f"ep={ep}: sorted={info['sorted_count']}/4 "
            f"(red={info['red_sorted']}/2, blue={info['blue_sorted']}/2)"
        )

    env.close()
    total_objs = args.episodes * 4
    print(f"Objects Sorted          : {total_sorted}/{total_objs} ({100.0 * total_sorted / total_objs:.1f}%)")
    print(f"  Red Cubes -> Red Bin  : {red_sorted}/{args.episodes * 2}")
    print(f"  Blue Cyls -> Blue Bin : {blue_sorted}/{args.episodes * 2}")
    print(f"Full 4/4 Clear Episodes : {full_clear}/{args.episodes}")
    print(f"Mean Step Latency (GPU) : {np.mean(latencies):.2f} ms (DINOv2 + HDML)")


if __name__ == "__main__":
    main()
