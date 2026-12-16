import gymnasium as gym
import mani_skill.envs  # 注册ManiSkill的所有环境
# 1. 创建组件装配任务环境（仅保留核心兼容参数）
from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper


import numpy as np
import cv2

from envs.maniskill import ManiskillWrapper





def print_obs_structure(obs, prefix=""):
    """
    打印嵌套字典结构的 observation，最底层是 np.ndarray，只打印 shape
    :param obs: 嵌套字典，叶子是 np.ndarray
    :param prefix: 内部递归用，不用管
    """
    # 如果是字典 → 递归打印
    if isinstance(obs, dict):
        for key, value in obs.items():
            current_path = f"{prefix}.{key}" if prefix else key
            # 如果下一层还是字典，先打印节点名
            if isinstance(value, dict):
                print(f"{current_path}:")
                print_obs_structure(value, prefix=current_path)
            # 如果是 ndarray → 打印 shape
            elif isinstance(value, np.ndarray):
                print(f"{current_path}: np.ndarray shape = {value.shape}")
            # 其他类型（兜底）
            else:
                print(f"{current_path}: {type(value).__name__}")
    
    # 兼容最外层直接是 array 的情况
    elif isinstance(obs, np.ndarray):
        print(f"np.ndarray shape = {obs.shape}")


def show_camera_images(obs, scale=4):
    base_rgb = obs["sensor_data"]["base_camera"]["rgb"]
    hand_rgb = obs["sensor_data"]["hand_camera"]["rgb"]
    base_gray = cv2.cvtColor(base_rgb, cv2.COLOR_RGB2GRAY)
    hand_gray = cv2.cvtColor(hand_rgb, cv2.COLOR_RGB2GRAY)
    base_canny = cv2.Canny(base_gray, threshold1=100, threshold2=200)
    hand_canny = cv2.Canny(hand_gray, threshold1=100, threshold2=200)

    if scale != 1:
        size = (base_rgb.shape[1] * scale, base_rgb.shape[0] * scale)
        base_rgb = cv2.resize(base_rgb, size, interpolation=cv2.INTER_NEAREST)
        hand_rgb = cv2.resize(hand_rgb, size, interpolation=cv2.INTER_NEAREST)
        base_canny = cv2.resize(base_canny, size, interpolation=cv2.INTER_NEAREST)
        hand_canny = cv2.resize(hand_canny, size, interpolation=cv2.INTER_NEAREST)

    cv2.imshow("base_camera_rgb", cv2.cvtColor(base_rgb, cv2.COLOR_RGB2BGR))
    cv2.imshow("hand_camera_rgb", cv2.cvtColor(hand_rgb, cv2.COLOR_RGB2BGR))
    cv2.imshow("base_camera_canny", base_canny)
    cv2.imshow("hand_camera_canny", hand_canny)
    print("Press any key in the image window to close.")
    cv2.waitKey(0)
    cv2.destroyAllWindows()


env = gym.make(
    "PegInsertionSide-v1",
    render_mode="rgb_array",
    control_mode="pd_ee_delta_pose",
    obs_mode="rgb",
    sensor_configs=dict(width=64, height=64)

)
env = CPUGymWrapper(env) # this also completely implements standard Gymnasium Env interface

raw_obs, info = env.reset()
show_camera_images(raw_obs)

env = ManiskillWrapper(env)

obs = env.reset()
print_obs_structure(obs)
print(obs["image"].shape)
env.close()
