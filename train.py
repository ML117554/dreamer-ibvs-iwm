import atexit
import datetime
import pathlib
import re
import sys
import warnings

import hydra
import torch

import tools
from buffer import Buffer
from dreamer import Dreamer
from envs import make_envs
from trainer import OnlineTrainer

warnings.filterwarnings("ignore")
sys.path.append(str(pathlib.Path(__file__).parent))
# torch.backends.cudnn.benchmark = True
torch.set_float32_matmul_precision("high")


_TIMESTAMPED_RUN_RE = re.compile(r"^\d{8}_\d{6}(?:_.+)?$")


def _resolve_run_logdir(config):
    base_logdir = pathlib.Path(config.logdir).expanduser()
    if _TIMESTAMPED_RUN_RE.match(base_logdir.name):
        return base_logdir
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    task_name = str(getattr(config.env, "task", "run")).strip() or "run"
    return base_logdir / f"{timestamp}_{task_name}"


@hydra.main(version_base=None, config_path="configs", config_name="configs")
def main(config):
    tools.set_seed_everywhere(config.seed)
    if config.deterministic_run:
        tools.enable_deterministic_run()
    logdir = _resolve_run_logdir(config)
    config.logdir = str(logdir)
    logdir.mkdir(parents=True, exist_ok=True)

    # Mirror stdout/stderr to a file under logdir while keeping console output.
    console_f = tools.setup_console_log(logdir, filename="console.log")
    atexit.register(lambda: console_f.close())

    print("Logdir", logdir)

    logger = tools.Logger(
        logdir,
        config=config,
        swanlab_project=getattr(config, "swanlab_project", "r2dreamer"),
        swanlab_name=getattr(config, "swanlab_name", None),
        swanlab_mode=getattr(config, "swanlab_mode", "cloud"),
    )
    logger.log_hydra_config(config)

    replay_buffer = Buffer(config.buffer)

    print("Create envs.")
    train_envs, eval_envs, obs_space, act_space = make_envs(config.env)

    print("Simulate agent.")
    agent = Dreamer(
        config.model,
        obs_space,
        act_space,
    ).to(config.device)

    policy_trainer = OnlineTrainer(config.trainer, replay_buffer, logger, logdir, train_envs, eval_envs)
    policy_trainer.begin(agent)

    items_to_save = {
        "agent_state_dict": agent.state_dict(),
        "optims_state_dict": tools.recursively_collect_optim_state_dict(agent),
    }
    torch.save(items_to_save, logdir / "latest.pt")


if __name__ == "__main__":
    main()
