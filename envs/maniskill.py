import numpy as np
import gymnasium as gym
import cv2


class ManiskillWrapper(gym.Env):
    """
        obs, info = env.reset()
        obs, reward, terminated, truncated, info = env.step(action)
    """
    def __init__(self, env,action_repeat=1):
        self._env = env
        self._action_repeat = action_repeat
        self._canny_threshold1 = 100
        self._canny_threshold2 = 200

    def _canny_rgb(self, image):
        image = np.asarray(image, dtype=np.uint8)
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, threshold1=self._canny_threshold1, threshold2=self._canny_threshold2)
        return edges[..., None]

    def step(self, action):
        assert np.isfinite(action).all(), action
        reward = 0
        for _ in range(self._action_repeat):
            obs, r, terminated, truncated, info = self._env.step(action)
            reward += r
            if terminated  or truncated :
                break
        obs_rnt = {}
        base_rgb = self._canny_rgb(obs["sensor_data"]["base_camera"]["rgb"])
        hand_rgb = self._canny_rgb(obs["sensor_data"]["hand_camera"]["rgb"])
        obs_rnt["image"] = np.concatenate([base_rgb, hand_rgb], axis=-1)

        obs_rnt["state"] = np.concatenate([obs["agent"]["qpos"], obs["agent"]["qvel"],obs["extra"]["tcp_pose"]], axis=-1)

        # There is no terminal state in DMC
        obs_rnt["is_terminal"] = terminated 
        obs_rnt["is_first"] = False
        obs_rnt["is_last"] = truncated 
        done = truncated 
        # discount=0.95
        info['discount']=1
        return obs_rnt, reward, done, info










    def reset(self):
        obs, info = self._env.reset()
        obs_rnt = {}
        base_rgb = self._canny_rgb(obs["sensor_data"]["base_camera"]["rgb"])
        hand_rgb = self._canny_rgb(obs["sensor_data"]["hand_camera"]["rgb"])
        obs_rnt["image"] = np.concatenate([base_rgb, hand_rgb], axis=-1)
        obs_rnt["state"] = np.concatenate([obs["agent"]["qpos"], obs["agent"]["qvel"],obs["extra"]["tcp_pose"]], axis=-1)

        obs_rnt["is_terminal"] = False
        obs_rnt["is_first"] = True
        obs_rnt["is_last"] = False
        return obs_rnt

    @property
    def observation_space(self):
        spaces = {}
        spaces["state"] = gym.spaces.Box(-np.inf, np.inf,(25,), dtype=np.float32)
        spaces["image"] = gym.spaces.Box(0, 255, (64,64) + (2,), dtype=np.uint8)
        return gym.spaces.Dict(spaces)


    def __getattr__(self, key):
        return getattr(self._env, key)
