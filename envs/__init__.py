from . import parallel, wrappers


def make_envs(config):
    def env_constructor(idx):
        return lambda: make_env(config, idx)

    train_envs = parallel.ParallelEnv(env_constructor, config.env_num, config.device)
    eval_envs = parallel.ParallelEnv(env_constructor, config.eval_episode_num, config.device)
    obs_space = train_envs.observation_space
    act_space = train_envs.action_space
    return train_envs, eval_envs, obs_space, act_space


def make_env(config, id):

    suite, task = config.task.split("_", 1)

    if suite == "dmc":
        import envs.dmc as dmc

        env = dmc.DeepMindControl(task, config.action_repeat, config.size, seed=config.seed + id)
        env = wrappers.NormalizeActions(env)
    elif suite == "atari":
        import envs.atari as atari

        env = atari.Atari(
            task,
            config.action_repeat,
            config.size,
            gray=config.gray,
            noops=config.noops,
            lives=config.lives,
            sticky=config.sticky,
            actions=config.actions,
            length=config.time_limit,
            pooling=config.pooling,
            aggregate=config.aggregate,
            resize=config.resize,
            autostart=config.autostart,
            clip_reward=config.clip_reward,
            seed=config.seed + id,
        )
        env = wrappers.OneHotAction(env)
    elif suite == "memorymaze":
        from envs.memorymaze import MemoryMaze

        env = MemoryMaze(task, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
    elif suite == "crafter":
        import envs.crafter as crafter

        env = crafter.Crafter(task, config.size, seed=config.seed + id)
        env = wrappers.OneHotAction(env)
    elif suite == "metaworld":
        import envs.metaworld as metaworld

        env = metaworld.MetaWorld(
            task,
            config.action_repeat,
            config.size,
            config.camera,
            config.seed + id,
        )
    elif suite == "maniskill":
        import gymnasium as gym
        import mani_skill.envs  # 注册ManiSkill的所有环境
        # 1. 创建组件装配任务环境（仅保留核心兼容参数）
        from mani_skill.utils.wrappers.gymnasium import CPUGymWrapper
        import envs.maniskill as maniskill
        env = gym.make(
            "PegInsertionSide-v1",
            render_mode="rgb_array",
            control_mode="pd_ee_delta_pose",
            obs_mode="rgb",
            sensor_configs=dict(width=64, height=64)
        )
        env = CPUGymWrapper(env) # this also completely implements standard Gymnasium Env interface
        env = maniskill.ManiskillWrapper(env)
    elif suite == "panda":
        import envs.panda_ibvs as panda_ibvs

        env = panda_ibvs.PandaIBVSDreamer(
            name=task,
            action_repeat=config.action_repeat,
            size=config.size,
            reward_type=getattr(config, "reward_type", None),
            render_mode=getattr(config, "render_mode", "rgb_array"),

            target_type=getattr(config, "target_type", "apriltag"),
            control_type=getattr(config, "control_type", "joints"),
            renderer=getattr(config, "renderer", "Tiny"),
            goal_image_path=getattr(config, "goal_image_path", ""),
            seed=config.seed + id,
        )
        env = wrappers.NormalizeActions(env)

    else:
        raise NotImplementedError(suite)
    

    env = wrappers.TimeLimit(env, config.time_limit // config.action_repeat)
    return wrappers.Dtype(env)
