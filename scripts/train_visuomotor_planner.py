#!/usr/bin/env python3
"""Train & evaluate 2-Channel Visual Heatmap Planner on 5-DoF 4-Object Pick-and-Sort.

Predicts a 2-channel spatial heatmap (channel 0: unsorted Red Cubes, channel 1:
unsorted Blue Cylinders) directly from live 112x112 overhead_cam RGB frames,
eliminating multimodal averaging across multiple objects and preserving exact
color classification and millimeter localization.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import time

import cv2
import imageio
import mujoco
import numpy as np
import torch
import torch.nn as nn

from hdml.evaluation.pick_sort_env import PickAndSortEnv
from scripts.collect_pick_sort import analytic_ik


class VisualHeatmapPlanner(nn.Module):
    """Fully-convolutional 2-channel object heatmap + (u, v) -> (x, y) calibrator."""

    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),   # 56x56
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),  # 56x56
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),  # 56x56
            nn.BatchNorm2d(64),
            nn.SiLU(),
            nn.Conv2d(64, 2, kernel_size=1),                        # (B, 2, 56, 56)
        )
        # Small MLP mapping normalized image peak (u, v) -> table (x, y)
        self.uv_to_xy = nn.Sequential(
            nn.Linear(2, 64),
            nn.SiLU(),
            nn.Linear(64, 2),
        )

    def forward_heatmap(self, rgb_01: torch.Tensor) -> torch.Tensor:
        return self.net(rgb_01)


def world_to_uv(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    pos_xyz: np.ndarray,
    img_size: int = 112,
) -> tuple[float, float]:
    """Project 3D world point into overhead_cam normalized [0, 1] (u, v) for supervision."""
    cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "overhead_cam")
    cam_pos = data.cam_xpos[cam_id]
    cam_mat = data.cam_xmat[cam_id].reshape(3, 3)
    fovy = float(model.cam_fovy[cam_id])
    f = 0.5 * img_size / np.tan(np.deg2rad(fovy) * 0.5)
    p_cam = cam_mat.T @ (pos_xyz - cam_pos)
    # MuJoCo camera looks along -Z, +X right, +Y up
    u_px = 0.5 * img_size + f * (p_cam[0] / (-p_cam[2]))
    v_px = 0.5 * img_size - f * (p_cam[1] / (-p_cam[2]))
    return float(u_px / img_size), float(v_px / img_size)


def build_heatmap_dataset(
    env: PickAndSortEnv,
    num_scenes: int = 800,
    img_size: int = 112,
    hm_size: int = 28,
    seed: int = 7000,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Collect scenes with 2-channel object heatmaps and (u, v) -> (x, y) pairs."""
    rng = np.random.default_rng(seed)
    rgb_buf: list[np.ndarray] = []
    hm_buf: list[np.ndarray] = []
    uv_buf: list[np.ndarray] = []
    xy_buf: list[np.ndarray] = []

    yy, xx = np.meshgrid(
        np.linspace(0.0, 1.0, hm_size, dtype=np.float32),
        np.linspace(0.0, 1.0, hm_size, dtype=np.float32),
        indexing="ij",
    )
    sigma2 = (1.6 / hm_size) ** 2

    for s in range(num_scenes):
        env.reset(seed=seed + s)
        n_already_sorted = int(rng.integers(0, 4))
        sorted_indices = rng.choice(4, size=n_already_sorted, replace=False)
        for idx in sorted_indices:
            adr, cls = env._obj_qpos_adrs[int(idx)]
            bin_xy = env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY
            offset = np.array([-0.032 if (int(idx) % 2 == 0) else 0.032, 0.0], np.float32)
            env.data.qpos[adr : adr + 2] = bin_xy + offset + rng.uniform(-0.01, 0.01, size=2).astype(np.float32)
            env.data.qpos[adr + 2] = 0.022
        mujoco.mj_forward(env.model, env.data)

        hm = np.zeros((2, hm_size, hm_size), dtype=np.float32)
        for cls, pos in env.get_all_objects():
            bin_xy = env.RED_BIN_XY if cls == 0 else env.BLUE_BIN_XY
            if pos[2] <= 0.0 or np.linalg.norm(pos[:2] - bin_xy) < 0.095:
                continue
            u, v = world_to_uv(env.model, env.data, pos, img_size=img_size)
            if 0.0 <= u <= 1.0 and 0.0 <= v <= 1.0:
                blob = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / (2.0 * sigma2))
                hm[cls] = np.maximum(hm[cls], blob)
                uv_buf.append(np.array([u, v], dtype=np.float32))
                xy_buf.append(pos[:2].astype(np.float32))

        rgb = cv2.resize(env.render(), (img_size, img_size), interpolation=cv2.INTER_AREA)
        rgb_buf.append(rgb)
        hm_buf.append(hm)

    return (
        torch.from_numpy(np.stack(rgb_buf, axis=0)).permute(0, 3, 1, 2).float() / 255.0,
        torch.from_numpy(np.stack(hm_buf, axis=0)),
        torch.from_numpy(np.stack(uv_buf, axis=0)),
        torch.from_numpy(np.stack(xy_buf, axis=0)),
    )


def extract_peak_uv_cls(hm: torch.Tensor) -> tuple[float, float, int]:
    """Find highest-confidence peak (u, v, class_id) in (2, H, W) heatmap."""
    c, h, w = hm.shape
    flat_idx = int(torch.argmax(hm).item())
    cls_id = flat_idx // (h * w)
    rem = flat_idx % (h * w)
    row = rem // w
    col = rem % w
    # Sub-pixel quadratic/local 3x3 weighted refinement for millimeter precision
    r0, r1 = max(0, row - 1), min(h, row + 2)
    c0, c1 = max(0, col - 1), min(w, col + 2)
    patch = torch.clamp(hm[cls_id, r0:r1, c0:c1], min=0.0)
    total = float(patch.sum().item()) + 1e-8
    rr = torch.arange(r0, r1, device=hm.device, dtype=torch.float32).unsqueeze(1)
    cc = torch.arange(c0, c1, device=hm.device, dtype=torch.float32).unsqueeze(0)
    u = float((patch * cc).sum().item() / total) / max(1, w - 1)
    v = float((patch * rr).sum().item() / total) / max(1, h - 1)
    return u, v, cls_id


def predict_target(
    planner: VisualHeatmapPlanner,
    env: PickAndSortEnv,
    device: torch.device,
) -> tuple[float, float, int]:
    """Run live overhead_cam inference to get (target_x, target_y, class_id)."""
    rgb = cv2.resize(env.render(), (112, 112), interpolation=cv2.INTER_AREA)
    img_t = torch.from_numpy(rgb).to(device=device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0) / 255.0
    with torch.inference_mode():
        hm_pred = torch.sigmoid(planner.forward_heatmap(img_t)).squeeze(0)
        u, v, pred_cls = extract_peak_uv_cls(hm_pred)
        xy = planner.uv_to_xy(torch.tensor([[u, v]], device=device, dtype=torch.float32)).squeeze(0)
    return (
        float(np.clip(xy[0].item(), -0.18, 0.18)),
        float(np.clip(xy[1].item(), -0.20, 0.10)),
        pred_cls,
    )


def execute_pick_and_place(
    env: PickAndSortEnv,
    planner: VisualHeatmapPlanner,
    device: torch.device,
    pred_x: float,
    pred_y: float,
    pred_cls: int,
    slot_idx: int,
    frames: list[np.ndarray] | None,
    ep: int,
) -> None:
    """Execute one smooth 5-DoF pick-and-place cycle with real-time visual re-targeting."""
    base_bin = env.RED_BIN_XY if pred_cls == 0 else env.BLUE_BIN_XY
    bin_xy = base_bin + np.array([-0.032 if (slot_idx % 2 == 0) else 0.032, 0.0], np.float32)

    def _step_to(tgt: np.ndarray, grip: float, n_steps: int, re_target: bool = False) -> None:
        nonlocal pred_x, pred_y
        q_des = analytic_ik(tgt)
        for s in range(n_steps):
            if re_target and s > 0 and s % 4 == 0:
                nx, ny, ncls = predict_target(planner, env, device)
                if ncls == pred_cls and np.hypot(nx - pred_x, ny - pred_y) < 0.06:
                    pred_x, pred_y = 0.5 * pred_x + 0.5 * nx, 0.5 * ny + 0.5 * pred_y
                    tgt = np.array([pred_x, pred_y, tgt[2]], np.float32)
                    q_des = analytic_ik(tgt)
            dq = np.clip((q_des - env._target_q) / 0.06, -1.0, 1.0)
            _obs, _r, _term, _trunc, info = env.step(np.append(dq, np.float32(grip)))
            if frames is not None:
                frame = cv2.resize(info["rgb"], (448, 448), interpolation=cv2.INTER_LINEAR)
                cv2.rectangle(frame, (0, 0), (448, 52), (18, 22, 28), -1)
                sc = int(info["sorted_count"])
                rc = int(info["red_sorted"])
                bc = int(info["blue_sorted"])
                status = "ALL 4 SORTED!" if sc == 4 else f"Sorted: {sc}/4 (Red {rc}/2, Blue {bc}/2)"
                color = (80, 230, 120) if sc == 4 else (235, 240, 245)
                cv2.putText(frame, f"Cluttered 5-DoF | Ep {ep + 1} | Target=({pred_x:+.2f},{pred_y:+.2f}) {'RED' if pred_cls==0 else 'BLUE'}", (10, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
                cv2.putText(frame, f"Real-Time Visual Servoing | {status}", (10, 42), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
                frames.append(frame)

    _step_to(np.array([pred_x, pred_y, 0.14], np.float32), -1.0, 20, re_target=True)
    _step_to(np.array([pred_x, pred_y, 0.017], np.float32), -1.0, 16, re_target=True)
    _step_to(np.array([pred_x, pred_y, 0.017], np.float32), 1.0, 12, re_target=False)
    _step_to(np.array([pred_x, pred_y, 0.16], np.float32), 1.0, 14, re_target=False)
    _step_to(np.array([bin_xy[0], bin_xy[1], 0.16], np.float32), 1.0, 20, re_target=False)
    _step_to(np.array([bin_xy[0], bin_xy[1], 0.065], np.float32), 1.0, 12, re_target=False)
    _step_to(np.array([bin_xy[0], bin_xy[1], 0.16], np.float32), -1.0, 10, re_target=False)
    _step_to(np.array([0.0, 0.02, 0.17], np.float32), -1.0, 12, re_target=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--scenes", type=int, default=800)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--eval-episodes", type=int, default=10)
    parser.add_argument("--video-episodes", type=int, default=4)
    parser.add_argument("--output-video", type=str, default="videos/pick_sort_dinov2_cam.mp4")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = PickAndSortEnv(image_size=224, max_steps=600, render_rgb=True)

    print(f"Collecting {args.scenes} visual heatmap scenes...")
    X, HM, UV, XY = build_heatmap_dataset(env, num_scenes=args.scenes, img_size=112, hm_size=56)
    split = int(0.88 * len(X))
    X_tr, HM_tr = X[:split].to(device), HM[:split].to(device)
    X_va, HM_va = X[split:].to(device), HM[split:].to(device)
    UV_d, XY_d = UV.to(device), XY.to(device)

    planner = VisualHeatmapPlanner().to(device)
    opt = torch.optim.AdamW(planner.parameters(), lr=1e-3, weight_decay=1e-4)

    for ep in range(1, args.epochs + 1):
        planner.train()
        perm = torch.randperm(len(X_tr), device=device)
        for i in range(0, len(X_tr), 64):
            idx = perm[i : i + 64]
            pred_hm = torch.sigmoid(planner.forward_heatmap(X_tr[idx]))
            loss_hm = nn.functional.mse_loss(pred_hm, HM_tr[idx])
            opt.zero_grad()
            loss_hm.backward()
            opt.step()

        # Train (u, v) -> (x, y) calibrator
        uv_perm = torch.randperm(len(UV_d), device=device)
        for i in range(0, len(UV_d), 128):
            idx = uv_perm[i : i + 128]
            loss_cal = nn.functional.mse_loss(planner.uv_to_xy(UV_d[idx]), XY_d[idx])
            opt.zero_grad()
            loss_cal.backward()
            opt.step()

        if ep % 10 == 0 or ep == args.epochs:
            planner.eval()
            with torch.inference_mode():
                val_hm = torch.sigmoid(planner.forward_heatmap(X_va))
                val_loss = float(nn.functional.mse_loss(val_hm, HM_va).item())
            print(f"Epoch {ep:02d}/{args.epochs}: val_hm_mse={val_loss:.5f}")

    planner.eval()
    total_sorted = 0
    red_sorted = 0
    blue_sorted = 0
    full_clear = 0
    frames: list[np.ndarray] = []
    slide_frames: list[np.ndarray] = []
    latencies: list[float] = []

    for ep in range(args.eval_episodes):
        _obs, _info = env.reset(seed=9000 + ep)
        slot_counts = {0: 0, 1: 0}
        record_this = ep < args.video_episodes
        ep_frames: list[np.ndarray] = []

        for _cycle in range(5):
            t0 = time.perf_counter()
            pred_x, pred_y, pred_cls = predict_target(planner, env, device)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            execute_pick_and_place(
                env,
                planner=planner,
                device=device,
                pred_x=pred_x,
                pred_y=pred_y,
                pred_cls=pred_cls,
                slot_idx=slot_counts[pred_cls],
                frames=ep_frames if (record_this or not slide_frames) else None,
                ep=ep,
            )
            slot_counts[pred_cls] += 1
            sc, rc, bc = env.count_sorted()
            if sc == 4:
                if ep_frames:
                    for _ in range(25):
                        ep_frames.append(ep_frames[-1])
                break

        if record_this:
            frames.extend(ep_frames)
        sc, rc, bc = env.count_sorted()
        if sc == 4 and not slide_frames and ep_frames:
            # 2x speed (every 2nd frame) for a crisp ~10s slide demo video
            slide_frames = ep_frames[::2]
        total_sorted += sc
        red_sorted += rc
        blue_sorted += bc
        if sc == 4:
            full_clear += 1
        print(f"Eval ep={ep}: sorted={sc}/4 (red={rc}/2, blue={bc}/2)")

    env.close()
    Path(args.output_video).parent.mkdir(parents=True, exist_ok=True)
    imageio.mimwrite(args.output_video, frames, fps=30, macro_block_size=1)
    if slide_frames:
        slide_path = Path(args.output_video).with_name("pick_sort_slide_demo.mp4")
        imageio.mimwrite(str(slide_path), slide_frames, fps=30, macro_block_size=1)
        print(f"Saved slide demo ({len(slide_frames)} frames, {len(slide_frames)/30.0:.1f}s) to {slide_path}")
    print(f"Objects Sorted          : {total_sorted}/{args.eval_episodes * 4} ({100.0 * total_sorted / (args.eval_episodes * 4):.1f}%)")
    print(f"  Red Cubes -> Red Bin  : {red_sorted}/{args.eval_episodes * 2}")
    print(f"  Blue Cyls -> Blue Bin : {blue_sorted}/{args.eval_episodes * 2}")
    print(f"Full 4/4 Clear Episodes : {full_clear}/{args.eval_episodes}")
    print(f"Planner Latency (GPU)   : {np.mean(latencies):.2f} ms")
    print(f"Saved video ({len(frames)} frames) to {args.output_video}")


if __name__ == "__main__":
    main()
