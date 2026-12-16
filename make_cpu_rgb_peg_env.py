import gymnasium as gym
import mani_skill.envs  # 注册ManiSkill的所有环境
# 1. 创建组件装配任务环境（仅保留核心兼容参数）
from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper

from envs.maniskill import ManiskillWrapper
import numpy as np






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
env = gym.make(
    "PegInsertionSide-v1",
    render_mode="rgb_array",
    control_mode="pd_ee_delta_pose",
    obs_mode="rgb",
    sensor_configs=dict(width=64, height=64)

)
env = CPUGymWrapper(env) # this also completely implements standard Gymnasium Env interface

env = ManiskillWrapper(env)

obs = env.reset()
print_obs_structure(obs)

a = env.action_space.sample()
obs, reward, done, info = env.step(a)

print_obs_structure(obs)
print(reward, done, info)
env.close()


