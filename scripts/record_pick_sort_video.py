#!/usr/bin/env python3
"""Record closed-loop 5-DoF Multi-Object Pick-and-Sort video from overhead_cam."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import imageio
import numpy as np
import torch
from transformers import AutoModel

from hdml.evaluation.pick_sort_env import PickAndSortEnv
from hdml.models.fusion import extract_dinov2_spatial_features
from hdml.models.hdml_model import HDMLModel
from hdml.utils.config import HDMLConfig


def annotate_frame(
    rgb: np.ndarray,
    ep: int,
    step: int,
    sorted_cnt: int,
    red_cnt: int,
    blue_cnt: int,
    success: bool,
) -> np.ndarray:
    frame = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_LINEAR)
    cv2.rectangle(frame, (0, 0), (448, 52), (18, 22, 28), -1)
    status = "ALL 4 SORTED!" if success else f"Sorted: {sorted_cnt}/4 (Red {red_cnt}/2, Blue {blue_cnt}/2)"
    color = (80, 230, 120) if success else (235, 240, 245)
    cv2.putText(
        frame,
        f"5-DoF Arm | Ep {ep + 1} | Step {step:03d}",
        (10, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"DINOv2 (8x8) + HDML | {status}",
        (10, 42),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.46,
        color,
        1,
        cv2.LINE_AA,
    )
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pick_sort_dinov2.yaml")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/pick_sort_dinov2/best_model.pt")
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--output", type=str, default="videos/pick_sort_dinov2_cam.mp4")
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

    frames: list[np.ndarray] = []
    total_sorted = 0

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
            obs, rew, _term, _trunc, info = env.step(act)
            act_hist.append(act)
            cur_rtg = cur_rtg - (rew / cfg.env.scale_return)

            frames.append(
                annotate_frame(
                    info["rgb"],
                    ep=ep,
                    step=t + 1,
                    sorted_cnt=int(info["sorted_count"]),
                    red_cnt=int(info["red_sorted"]),
                    blue_cnt=int(info["blue_sorted"]),
                    success=bool(info["is_success"]),
                )
            )
            if info["is_success"]:
                for _ in range(15):
                    frames.append(frames[-1])
                break

        total_sorted += int(info["sorted_count"])

    env.close()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(str(out_path), frames, fps=25, macro_block_size=1)
    print(f"Saved {len(frames)} frames ({total_sorted}/{args.episodes * 4} objects sorted) to {out_path}")


if __name__ == "__main__":
    main()
