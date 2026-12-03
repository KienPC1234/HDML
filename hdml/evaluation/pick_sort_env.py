"""MuJoCo 3D Articulated 5-DoF Arm + Multi-Object Pick-and-Sort environment.

The robot is an articulated 4-revolute-joint arm (base yaw, shoulder pitch,
elbow pitch, wrist pitch) with a 2-finger parallel gripper (5D action space:
4 joint deltas + gripper command).

Each episode spawns 4 objects (2 red cubes, 2 blue cylinders) in a cluttered
workspace pile. The policy must sort red cubes into the left red bin and blue
cylinders into the right blue bin using only proprioception (13D, no object
poses or classes) and the overhead RGB camera (224x224x3).
"""
from __future__ import annotations

import os
from typing import Any

import gymnasium as gym
from gymnasium import spaces
import mujoco
import numpy as np

os.environ.setdefault("MUJOCO_GL", "egl")

_ARTICULATED_PICK_SORT_XML = """
<mujoco model="articulated_pick_and_sort">
  <compiler angle="radian"/>
  <option timestep="0.002" iterations="60" solver="Newton" gravity="0 0 -9.81"/>
  <visual>
    <global offwidth="256" offheight="256"/>
  </visual>

  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="0.88 0.89 0.91" rgb2="0.80 0.82 0.85" width="512" height="512"/>
    <material name="table_mat" texture="grid" texrepeat="6 6" reflectance="0.05"/>
  </asset>

  <worldbody>
    <light pos="0 -0.15 1.5" dir="0 0.1 -1" diffuse="0.92 0.92 0.92" specular="0.25 0.25 0.25"/>
    <body name="workspace_center" pos="0 0.02 0.02"/>
    <camera name="overhead_cam" pos="0 0.44 0.62" mode="targetbody" target="workspace_center" fovy="52"/>

    <!-- Workspace Table -->
    <geom name="table" type="box" pos="0 0 -0.02" size="0.48 0.38 0.02" material="table_mat" friction="1.0 0.005 0.0001"/>

    <!-- Left Red Sorting Bin at (-0.22, 0.14) -->
    <body name="red_bin" pos="-0.22 0.14 0.0">
      <geom name="red_bin_pad" type="box" pos="0 0 0.003" size="0.095 0.095 0.003" rgba="0.88 0.18 0.18 1"/>
      <geom type="box" pos="0 0.095 0.018" size="0.10 0.006 0.018" rgba="0.72 0.12 0.12 1"/>
      <geom type="box" pos="0 -0.095 0.018" size="0.10 0.006 0.018" rgba="0.72 0.12 0.12 1"/>
      <geom type="box" pos="-0.095 0 0.018" size="0.006 0.095 0.018" rgba="0.72 0.12 0.12 1"/>
      <geom type="box" pos="0.095 0 0.018" size="0.006 0.095 0.018" rgba="0.72 0.12 0.12 1"/>
    </body>

    <!-- Right Blue Sorting Bin at (0.22, 0.14) -->
    <body name="blue_bin" pos="0.22 0.14 0.0">
      <geom name="blue_bin_pad" type="box" pos="0 0 0.003" size="0.095 0.095 0.003" rgba="0.16 0.38 0.90 1"/>
      <geom type="box" pos="0 0.095 0.018" size="0.10 0.006 0.018" rgba="0.10 0.26 0.72 1"/>
      <geom type="box" pos="0 -0.095 0.018" size="0.10 0.006 0.018" rgba="0.10 0.26 0.72 1"/>
      <geom type="box" pos="-0.095 0 0.018" size="0.006 0.095 0.018" rgba="0.10 0.26 0.72 1"/>
      <geom type="box" pos="0.095 0 0.018" size="0.006 0.095 0.018" rgba="0.10 0.26 0.72 1"/>
    </body>

    <!-- Articulated 4-DoF Robot Arm mounted at (0, -0.27, 0) -->
    <body name="arm_base" pos="0 -0.27 0.0">
      <geom type="cylinder" pos="0 0 0.04" size="0.055 0.04" rgba="0.22 0.24 0.28 1"/>

      <body name="turret" pos="0 0 0.08" gravcomp="1">
        <joint name="j_base" type="hinge" axis="0 0 1" range="-2.4 2.4" damping="4.0" armature="0.08"/>
        <geom type="cylinder" pos="0 0 0.04" size="0.038 0.04" rgba="0.30 0.33 0.38 1" contype="0" conaffinity="0"/>

        <body name="upper_arm" pos="0 0 0.08" gravcomp="1">
          <joint name="j_shoulder" type="hinge" axis="1 0 0" range="-1.8 1.8" damping="4.0" armature="0.08"/>
          <geom type="capsule" fromto="0 0 0 0 0.26 0.22" size="0.022" rgba="0.92 0.45 0.14 1" contype="0" conaffinity="0"/>

          <body name="forearm" pos="0 0.26 0.22" gravcomp="1">
            <joint name="j_elbow" type="hinge" axis="1 0 0" range="-2.4 2.4" damping="3.0" armature="0.06"/>
            <geom type="capsule" fromto="0 0 0 0 0.22 -0.14" size="0.018" rgba="0.30 0.33 0.38 1" contype="0" conaffinity="0"/>

            <body name="wrist_link" pos="0 0.22 -0.14" gravcomp="1">
              <joint name="j_wrist" type="hinge" axis="1 0 0" range="-2.4 2.4" damping="2.0" armature="0.04"/>
              <geom type="cylinder" pos="0 0 -0.02" size="0.016 0.022" rgba="0.22 0.24 0.28 1" contype="0" conaffinity="0"/>
              <geom name="palm" type="box" pos="0 0 -0.045" size="0.052 0.014 0.008" rgba="0.25 0.27 0.32 1" contype="0" conaffinity="0"/>
              <site name="ee_site" pos="0 0 -0.086" size="0.008" rgba="0 1 0 0"/>

              <body name="left_finger" pos="-0.042 0 -0.079" gravcomp="1">
                <joint name="jgrip_l" type="slide" axis="1 0 0" range="0.0 0.036" damping="2.0" armature="0.01"/>
                <geom name="left_finger_geom" type="box" size="0.006 0.016 0.025" rgba="0.14 0.15 0.18 1" condim="4" friction="2.2 0.05 0.002"/>
              </body>

              <body name="right_finger" pos="0.042 0 -0.079" gravcomp="1">
                <joint name="jgrip_r" type="slide" axis="-1 0 0" range="0.0 0.036" damping="2.0" armature="0.01"/>
                <geom name="right_finger_geom" type="box" size="0.006 0.016 0.025" rgba="0.14 0.15 0.18 1" condim="4" friction="2.2 0.05 0.002"/>
              </body>
            </body>
          </body>
        </body>
      </body>
    </body>

    <!-- 4-Object Cluttered Pile: 2 Red Cubes + 2 Blue Cylinders -->
    <body name="red_cube_0" pos="-0.06 -0.05 0.019">
      <freejoint name="red_cube_0_free"/>
      <geom type="box" size="0.018 0.018 0.018" rgba="0.92 0.16 0.16 1" mass="0.06" condim="4" friction="1.8 0.03 0.002"/>
    </body>
    <body name="red_cube_1" pos="0.06 -0.05 0.019">
      <freejoint name="red_cube_1_free"/>
      <geom type="box" size="0.018 0.018 0.018" rgba="0.92 0.16 0.16 1" mass="0.06" condim="4" friction="1.8 0.03 0.002"/>
    </body>
    <body name="blue_cyl_0" pos="-0.06 0.04 0.018">
      <freejoint name="blue_cyl_0_free"/>
      <geom type="box" size="0.023 0.014 0.017" rgba="0.14 0.38 0.94 1" mass="0.07" condim="4" friction="2.0 0.03 0.002"/>
    </body>
    <body name="blue_cyl_1" pos="0.06 0.04 0.018">
      <freejoint name="blue_cyl_1_free"/>
      <geom type="box" size="0.023 0.014 0.017" rgba="0.14 0.38 0.94 1" mass="0.07" condim="4" friction="2.0 0.03 0.002"/>
    </body>
  </worldbody>

  <actuator>
    <position name="act_base" joint="j_base" kp="160" kv="24" ctrlrange="-2.4 2.4"/>
    <position name="act_shoulder" joint="j_shoulder" kp="180" kv="26" ctrlrange="-1.8 1.8"/>
    <position name="act_elbow" joint="j_elbow" kp="160" kv="24" ctrlrange="-2.4 2.4"/>
    <position name="act_wrist" joint="j_wrist" kp="130" kv="18" ctrlrange="-2.4 2.4"/>
    <position name="act_gl" joint="jgrip_l" kp="240" kv="10" ctrlrange="0.0 0.036"/>
    <position name="act_gr" joint="jgrip_r" kp="240" kv="10" ctrlrange="0.0 0.036"/>
  </actuator>
</mujoco>
"""


class PickAndSortEnv(gym.Env):
    """Articulated 5-DoF arm MuJoCo Multi-Object Pick-and-Sort environment."""

    RED_BIN_XY = np.array([-0.22, 0.14], dtype=np.float32)
    BLUE_BIN_XY = np.array([0.22, 0.14], dtype=np.float32)
    HOME_Q = np.array([0.0, 0.25, -0.45, 0.20], dtype=np.float32)
    OBJECT_NAMES: tuple[tuple[str, int], ...] = (
        ("red_cube_0_free", 0),
        ("red_cube_1_free", 0),
        ("blue_cyl_0_free", 1),
        ("blue_cyl_1_free", 1),
    )

    def __init__(
        self,
        image_size: int = 224,
        max_steps: int = 420,
        frame_skip: int = 10,
        render_rgb: bool = True,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.max_steps = max_steps
        self.frame_skip = frame_skip
        self.render_rgb = render_rgb

        self.model = mujoco.MjModel.from_xml_string(_ARTICULATED_PICK_SORT_XML)
        self.data = mujoco.MjData(self.model)
        self._ee_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "ee_site")
        self._obj_qpos_adrs: list[tuple[int, int]] = [
            (
                int(self.model.jnt_qposadr[mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, name)]),
                cls,
            )
            for name, cls in self.OBJECT_NAMES
        ]
        self._renderer: mujoco.Renderer | None = (
            mujoco.Renderer(self.model, height=image_size, width=image_size)
            if render_rgb
            else None
        )

        # Action (5D): [dq_base, dq_shoulder, dq_elbow, dq_wrist, grip_cmd] in [-1, 1]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(5,), dtype=np.float32)
        # Proprioception (13D): [4 arm q, 2 grip q, 4 arm dq, ee_x, ee_y, ee_z]
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32)

        self.step_count: int = 0
        self._target_q = self.HOME_Q.copy()
        self._grip_cmd: float = 0.0

    def get_ee_pos(self) -> np.ndarray:
        """Return 3D position of the gripper tip site."""
        return self.data.site_xpos[self._ee_site_id].astype(np.float32).copy()

    def get_all_objects(self) -> list[tuple[int, np.ndarray]]:
        """Return [(object_class, pos_xyz), ...] for all 4 objects (for oracle/metrics)."""
        return [
            (cls, self.data.qpos[adr : adr + 3].astype(np.float32).copy())
            for adr, cls in self._obj_qpos_adrs
        ]

    def count_sorted(self) -> tuple[int, int, int]:
        """Return (total_sorted, red_sorted, blue_sorted)."""
        red_ok = 0
        blue_ok = 0
        for cls, pos in self.get_all_objects():
            bin_xy = self.RED_BIN_XY if cls == 0 else self.BLUE_BIN_XY
            if float(np.linalg.norm(pos[:2] - bin_xy)) < 0.095 and 0.0 < pos[2] < 0.075:
                if cls == 0:
                    red_ok += 1
                else:
                    blue_ok += 1
        return red_ok + blue_ok, red_ok, blue_ok

    def _get_proprio(self) -> np.ndarray:
        q_arm = self.data.qpos[0:4].astype(np.float32)
        q_grip = self.data.qpos[4:6].astype(np.float32)
        dq_arm = self.data.qvel[0:4].astype(np.float32)
        ee_pos = self.get_ee_pos()
        return np.concatenate([q_arm, q_grip, dq_arm, ee_pos], dtype=np.float32)

    def render(self) -> np.ndarray:
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, height=self.image_size, width=self.image_size)
        self._renderer.update_scene(self.data, camera="overhead_cam")
        return self._renderer.render().copy()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.step_count = 0
        self._target_q = self.HOME_Q.copy()
        self._grip_cmd = 0.0

        self.data.qpos[0:4] = self.HOME_Q
        self.data.ctrl[0:4] = self.HOME_Q
        self.data.ctrl[4:6] = 0.0

        # Spawn 4 objects in a tightly cluttered pile so touching one can shift neighbors
        placed_xy: list[np.ndarray] = []
        for adr, _cls in self._obj_qpos_adrs:
            for _ in range(150):
                xy = np.array(
                    [
                        float(self.np_random.uniform(-0.085, 0.085)),
                        float(self.np_random.uniform(-0.075, 0.045)),
                    ],
                    dtype=np.float32,
                )
                if all(float(np.linalg.norm(xy - p)) >= 0.052 for p in placed_xy):
                    placed_xy.append(xy)
                    break
            else:
                xy = np.array([0.0, 0.0], dtype=np.float32)
            self.data.qpos[adr : adr + 3] = [xy[0], xy[1], 0.019]
            self.data.qpos[adr + 3 : adr + 7] = [1.0, 0.0, 0.0, 0.0]

        mujoco.mj_forward(self.model, self.data)
        for _ in range(15):
            mujoco.mj_step(self.model, self.data)

        total_sorted, red_ok, blue_ok = self.count_sorted()
        info: dict[str, Any] = {
            "sorted_count": total_sorted,
            "red_sorted": red_ok,
            "blue_sorted": blue_ok,
            "is_success": False,
        }
        if self.render_rgb:
            info["rgb"] = self.render()
        return self._get_proprio(), info

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        self._target_q = np.clip(
            self._target_q + act[:4] * 0.06,
            np.array([-2.3, -1.7, -2.3, -2.3], dtype=np.float32),
            np.array([2.3, 1.7, 2.3, 2.3], dtype=np.float32),
        )
        self._grip_cmd = 0.032 if act[4] > 0.0 else 0.0

        self.data.ctrl[0:4] = self._target_q
        self.data.ctrl[4] = self._grip_cmd
        self.data.ctrl[5] = self._grip_cmd

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self.step_count += 1
        total_sorted, red_ok, blue_ok = self.count_sorted()

        # Dense shaping over unsorted objects
        ee_pos = self.get_ee_pos()
        unsorted_dists: list[float] = []
        bin_dists: list[float] = []
        for cls, pos in self.get_all_objects():
            bin_xy = self.RED_BIN_XY if cls == 0 else self.BLUE_BIN_XY
            d_bin = float(np.linalg.norm(pos[:2] - bin_xy))
            bin_dists.append(d_bin)
            if d_bin >= 0.095 and pos[2] > 0.0:
                unsorted_dists.append(float(np.linalg.norm(ee_pos - pos)))

        d_reach = min(unsorted_dists) if unsorted_dists else 0.0
        reward = -0.3 * d_reach - 0.5 * float(np.mean(bin_dists)) + 2.5 * float(total_sorted)
        is_success = total_sorted == 4 and self._grip_cmd == 0.0
        if is_success:
            reward += 5.0

        truncated = self.step_count >= self.max_steps
        info: dict[str, Any] = {
            "sorted_count": total_sorted,
            "red_sorted": red_ok,
            "blue_sorted": blue_ok,
            "is_success": is_success,
        }
        if self.render_rgb:
            info["rgb"] = self.render()
        return self._get_proprio(), float(reward), False, truncated, info

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
