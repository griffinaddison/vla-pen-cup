"""
Gym‑like wrapper around the MuJoCo pen→cup environment.

This module provides a simple class `PenCupEnv` with `reset()`, `step(action)`
and `render()` methods.  It loads the MuJoCo scene from `mujoco_scene.xml`
and exposes a continuous action space corresponding to 6‑DoF end‑effector
motions (Δx, Δy, Δz, Δyaw) plus a gripper open/close scalar.  Observations
include an RGB image from the fixed camera and optionally proprioception
(end‑effector pose).

Student tasks:
  - You should **not** need to modify this file for the core coursework.
  - Feel free to inspect and adjust physical parameters (e.g., object sizes
    or camera poses) as you iterate on the project.

Requirements:
  - `mujoco` and `mujoco-python` packages must be installed.
  - `numpy` and `cv2` for image processing.
"""

import os
from typing import Tuple, Dict, Optional

import numpy as np

try:
    import mujoco
    import mujoco.viewer
except ImportError as e:
    raise ImportError(
        "MuJoCo and mujoco-python are required. Install via pip install mujoco==3.1.0"
    ) from e


def _quat_from_yaw_z(yaw: float) -> np.ndarray:
    """Return quaternion [w, x, y, z] for a rotation of `yaw` radians about +Z.

    MuJoCo uses [w, x, y, z] ordering and freejoint qpos stores [x, y, z, qw, qx, qy, qz].
    """
    half = 0.5 * yaw
    w = np.cos(half)
    z = np.sin(half)
    return np.array([w, 0.0, 0.0, z], dtype=float)


def _yaw_from_quat_z(quat: np.ndarray) -> float:
    """Extract yaw (rotation about Z) from quaternion [w, x, y, z].

    Uses standard yaw = atan2(2*(w*z + x*y), 1 - 2*(y*y + z*z)).
    """
    w, x, y, z = quat
    s1 = 2.0 * (w * z + x * y)
    c1 = 1.0 - 2.0 * (y * y + z * z)
    return float(np.arctan2(s1, c1))


class PenCupEnv:
    def __init__(
        self,
        xml_path: Optional[str] = None,
        image_size: int = 224,
        include_proprio: bool = False,
    ):
        """Initialize the environment.

        Args:
            xml_path: Optional override path to the MuJoCo scene XML.  If None,
                uses the default `mujoco_scene.xml` in the same folder.
            image_size: Square size (pixels) for rendered RGB observations.
            include_proprio: Whether to include end‑effector pose in the observation.
        """
        if xml_path is None:
            this_dir = os.path.dirname(os.path.realpath(__file__))
            xml_path = os.path.join(this_dir, "mujoco_scene.xml")
        if not os.path.exists(xml_path):
            raise FileNotFoundError(f"MuJoCo scene file not found: {xml_path}")

        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        self.image_size = image_size
        self.include_proprio = include_proprio

        # Set up offscreen renderer
        self._renderer = mujoco.Renderer(self.model, width=image_size, height=image_size)

        # Locate pen freejoint indices robustly via joint name
        pen_jid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "pen_free")
        if pen_jid < 0:
            raise RuntimeError("Could not find joint named 'pen_free' in the model. Ensure XML defines <freejoint name=\"pen_free\"/> under the pen body.")
        self._pen_qpos_adr = int(self.model.jnt_qposadr[pen_jid])  # start index in qpos
        # Convenience slices for position (x,y,z) and quaternion (w,x,y,z)
        self._pen_pos_slice = slice(self._pen_qpos_adr, self._pen_qpos_adr + 3)
        self._pen_quat_slice = slice(self._pen_qpos_adr + 3, self._pen_qpos_adr + 7)

        # Save initial state for deterministic resets
        self._initial_state = self.data.qpos.copy(), self.data.qvel.copy()

    def reset(self) -> Dict[str, np.ndarray]:
        """Reset the environment to a random initial state.

        Randomizes the pen yaw and position within a small region.  Resets
        velocities to zero.  Returns the initial observation.
        """
        # Restore initial joint positions/velocities
        qpos, qvel = self._initial_state
        self.data.qpos[:] = qpos
        self.data.qvel[:] = qvel

        # Randomize pen yaw and xy position within ±0.05 m
        # Find pen position indices (3 translation + 4 quaternion) for the freejoint.
        # For simplicity, we assume the freejoint is first and thus at qpos indices 0:7.
        # To generalize, query `jnt_qposadr` via model and the joint id.
        # random xy translation
        dx = np.random.uniform(-0.05, 0.05)
        dy = np.random.uniform(-0.05, 0.05)
        self.data.qpos[self._pen_qpos_adr + 0] = qpos[self._pen_qpos_adr + 0] + dx
        self.data.qpos[self._pen_qpos_adr + 1] = qpos[self._pen_qpos_adr + 1] + dy
        # random yaw (rotation about z axis)
        yaw = np.random.uniform(-np.pi, np.pi)
        self.data.qpos[self._pen_quat_slice] = _quat_from_yaw_z(yaw)

        mujoco.mj_forward(self.model, self.data)
        return self._get_obs()

    def step(self, action: np.ndarray) -> Tuple[Dict[str, np.ndarray], float, bool, dict]:
        """Step the environment forward one time step.

        Args:
            action: Numpy array of shape (5,) containing [Δx, Δy, Δz, Δyaw, gripper].

        Returns:
            obs: Observation dictionary
            reward: Always 0 (sparse reward environment)
            done: Episode termination flag
            info: Additional info (empty)
        """
        assert action.shape == (5,), f"Expected action of shape (5,), got {action.shape}"
        # Update pen pose and gripper logic here.
        # In this skeleton, we simply integrate the end‑effector motion directly onto the pen.
        # NOTE: This is a placeholder.  A proper controller should translate end‑effector
        #       commands to joint torques or positions.  Feel free to implement your own.
        # Apply translation to pen qpos
        self.data.qpos[self._pen_pos_slice] += action[0:3]
        # Apply yaw rotation about Z using quaternion math
        quat = self.data.qpos[self._pen_quat_slice].copy()  # [qw, qx, qy, qz]
        yaw_old = _yaw_from_quat_z(quat)
        yaw_new = yaw_old + float(action[3])
        self.data.qpos[self._pen_quat_slice] = _quat_from_yaw_z(yaw_new)

        # Step the simulation forward
        mujoco.mj_step(self.model, self.data)

        # Termination logic: end after fixed horizon or when pen in cup
        done = False  # you may implement a termination condition
        reward = 0.0
        info = {}
        return self._get_obs(), reward, done, info

    def _get_obs(self) -> Dict[str, np.ndarray]:
        """Render the current frame and package observations."""
        # Render RGB image
        self._renderer.update_scene(self.data, camera_name="cam")
        rgb = self._renderer.render().copy()
        obs = {"rgb": rgb}
        if self.include_proprio:
            obs["proprio"] = self.data.qpos.copy()
        return obs

    def render(self) -> np.ndarray:
        """Return the current RGB observation for interactive inspection."""
        return self._get_obs()["rgb"]

    def close(self):
        """Clean up any Mujoco viewer resources (optional)."""
        # In offscreen mode there's nothing to close, but viewer requires cleanup
        pass


if __name__ == "__main__":
    env = PenCupEnv(image_size=256)
    obs = env.reset()
    print("Initial observation keys:", obs.keys())
    for _ in range(10):
        random_action = np.zeros(5)
        obs, reward, done, info = env.step(random_action)
        if done:
            break
    import cv2
    cv2.imwrite("initial_frame.png", obs["rgb"])
    print("Wrote initial frame to initial_frame.png")
