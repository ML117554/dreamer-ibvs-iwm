from __future__ import annotations

import importlib
from pathlib import Path

import cv2
import gymnasium as gym
import numpy as np


_REPO_ROOT = Path(__file__).resolve().parents[1]


def _resolve_data_path(path_str: str) -> Path:
    path = Path(path_str).expanduser()
    if path.is_absolute():
        return path
    return (_REPO_ROOT / path).resolve()


class PandaIBVSDreamer(gym.Env):
    """Dreamer-compatible wrapper around the local Panda IBVS environment."""

    metadata = {}

    def __init__(
        self,
        name="v3",
        action_repeat=1,
        size=(64, 64),
        reward_type=None,
        render_mode="rgb_array",
        control_type="joints",
        target_type="",
        renderer="Tiny",
        goal_image_path="",
        seed=0,
    ):
        del seed
        try:
            importlib.import_module("panda_gym")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Failed to import Panda IBVS dependencies. "
                "Install at least `pybullet` and `transforms3d`."
            ) from exc

        env_name = {
            "v3": "PandaIBVSEnv-v3",
            "dense_v3": "PandaIBVSEnvDense-v3",
        }.get(name, name)

        kwargs = {
            "render_mode": render_mode,
            "control_type": control_type,
            "renderer": renderer,
            "target_type":target_type
        }
        if reward_type is not None:
            kwargs["reward_type"] = reward_type
        try:
            self._env = gym.make(env_name, **kwargs)
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "Failed to construct Panda IBVS env. "
                "This environment needs `pybullet` and `transforms3d` installed."
            ) from exc
        self._action_repeat = int(action_repeat)
        self._size = tuple(size)
        self.reward_range = [-np.inf, np.inf]

        task = self._env.unwrapped.task
        robot = self._env.unwrapped.robot
        if (task.image_height, task.image_width) != self._size:
            raise ValueError(
                f"Panda IBVS image size is fixed at {(task.image_height, task.image_width)}, "
                f"got {self._size}."
            )
        self._proprio_size = int(robot.get_IBVS_obs().shape[0])
        self._goal_image = self._load_goal_image(goal_image_path, task)
        self._sync_task_goal(task)

        self.observation_space = gym.spaces.Dict(
            {
                "image": gym.spaces.Box(0, 255, self._size + (1,), dtype=np.uint8),
                "goal_image": gym.spaces.Box(0, 255, self._size + (1,), dtype=np.uint8),
                "proprio": gym.spaces.Box(
                    -np.inf,
                    np.inf,
                    shape=(self._proprio_size,),
                    dtype=np.float32,
                ),
                "is_first": gym.spaces.Box(0, 1, shape=(), dtype=np.bool_),
                "is_last": gym.spaces.Box(0, 1, shape=(), dtype=np.bool_),
                "is_terminal": gym.spaces.Box(0, 1, shape=(), dtype=np.bool_),
            }
        )
        self.action_space = gym.spaces.Box(
            low=np.asarray(self._env.action_space.low, dtype=np.float32),
            high=np.asarray(self._env.action_space.high, dtype=np.float32),
            dtype=np.float32,
        )

    def _load_goal_image(self, goal_image_path, task):
        if goal_image_path:
            image_path = _resolve_data_path(goal_image_path)
            if not image_path.exists():
                raise FileNotFoundError(f"Goal image not found: {image_path}")
            goal_image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)
            if goal_image is None:
                raise RuntimeError(f"Failed to load goal image from {image_path}")
            if goal_image.shape != self._size:
                goal_image = cv2.resize(goal_image, self._size[::-1], interpolation=cv2.INTER_NEAREST)
            return goal_image[:, :, None].astype(np.uint8)
        return task.get_goal_image().astype(np.uint8)

    def _sync_task_goal(self, task):
        task.goal_image = self._goal_image.copy()
        task.goal = task._sample_goal()

    def _convert_obs(self, obs, is_first, is_last, is_terminal):
        return {
            "image": obs["image"],
            "goal_image": self._goal_image,
            "proprio": np.asarray(obs["observation"][: self._proprio_size], dtype=np.float32),
            "is_first": bool(is_first),
            "is_last": bool(is_last),
            "is_terminal": bool(is_terminal),
        }

    def step(self, action):
        action = np.asarray(action, dtype=np.float32)
        total_reward = 0.0
        terminated = False
        truncated = False
        obs = None
        info = {}
        for _ in range(self._action_repeat):
            obs, reward, terminated, truncated, info = self._env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        done = bool(terminated or truncated)
        dreamer_obs = self._convert_obs(
            obs,
            is_first=False,
            is_last=done,
            is_terminal=terminated,
        )
        info = dict(info)
        info["discount"] = np.array(0.0 if terminated else 1.0, dtype=np.float32)
        return dreamer_obs, float(total_reward), done, info

    def reset(self, *, seed=None, options=None):
        obs, _ = self._env.reset(seed=seed, options=options)
        return self._convert_obs(obs, is_first=True, is_last=False, is_terminal=False)

    def close(self):
        self._env.close()

    def render(self, *args, **kwargs):
        del args, kwargs
        return self._env.render()
