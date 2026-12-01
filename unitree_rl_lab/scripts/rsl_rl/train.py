# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Script to train RL agent with RSL-RL."""

"""Launch Isaac Sim Simulator first."""


import gymnasium as gym
import pathlib
import sys

sys.path.insert(0, f"{pathlib.Path(__file__).parent.parent}")
from list_envs import import_packages  # noqa: F401

sys.path.pop(0)

tasks = []
for task_spec in gym.registry.values():
    if "Unitree" in task_spec.id and "Isaac" not in task_spec.id:
        tasks.append(task_spec.id)

import argparse
import json
import math

import argcomplete

from isaaclab.app import AppLauncher

# local imports
import cli_args  # isort: skip

# add argparse arguments
parser = argparse.ArgumentParser(description="Train an RL agent with RSL-RL.")
parser.add_argument("--video", action="store_true", default=False, help="Record videos during training.")
parser.add_argument("--video_length", type=int, default=200, help="Length of the recorded video (in steps).")
parser.add_argument("--video_interval", type=int, default=2000, help="Interval between video recordings (in steps).")
parser.add_argument("--num_envs", type=int, default=None, help="Number of environments to simulate.")
parser.add_argument("--task", type=str, default=None, choices=tasks, help="Name of the task.")
parser.add_argument("--seed", type=int, default=None, help="Seed used for the environment")
parser.add_argument("--max_iterations", type=int, default=None, help="RL Policy training iterations.")
parser.add_argument("--pickup_balance", action="store_true", help="Fine-tune G1 balance during a recorded reach and lift.")
parser.add_argument("--pickup_trace", type=pathlib.Path, help="Successful fixed-base pickup trace from play_yolo.py.")
parser.add_argument("--pickup_drift_weight", type=float, default=-0.5, help="Pickup-only drift penalty weight.")
parser.add_argument("--inspire_urdf", help="Path to the G1 Inspire DFQ URDF for pickup or SHOP reachability geometry.")
parser.add_argument("--shop_mission", action="store_true", help="Fine-tune the G1 to walk to the stance strip and face the apple.")
parser.add_argument("--shop_round_trip", action="store_true", help="Continue the SHOP mission through pickup and delivery.")
parser.add_argument("--shop_smoke_steps", type=int, default=0, help="Run checkpoint-only SHOP playback for up to N steps.")
parser.add_argument("--shop_yolo_model", default="yolov8n-seg.pt", help="YOLO segmentation weights for SHOP.")
parser.add_argument("--shop_conf", type=float, default=0.25, help="Minimum confidence for the SHOP apple detector.")
parser.add_argument("--shop_detect_every", type=int, default=5, help="SHOP detection interval in control steps.")
parser.add_argument(
    "--distributed", action="store_true", default=False, help="Run training with multiple GPUs or nodes."
)
# append RSL-RL cli arguments
cli_args.add_rsl_rl_args(parser)
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
argcomplete.autocomplete(parser)
args_cli, hydra_args = parser.parse_known_args()
if args_cli.pickup_balance:
    if args_cli.task != "Unitree-G1-29dof-Velocity" or not args_cli.checkpoint or not args_cli.pickup_trace:
        parser.error("--pickup_balance requires the G1 velocity task, --checkpoint, and --pickup_trace")
    if not math.isfinite(args_cli.pickup_drift_weight) or args_cli.pickup_drift_weight >= 0:
        parser.error("--pickup_drift_weight must be finite and negative")
elif args_cli.pickup_trace:
    parser.error("--pickup_trace requires --pickup_balance")
if args_cli.shop_mission:
    if args_cli.task != "Unitree-G1-29dof-Velocity" or not args_cli.checkpoint:
        parser.error("--shop_mission requires the G1 velocity task and --checkpoint")
    if args_cli.pickup_balance:
        parser.error("--shop_mission and --pickup_balance are separate training modes")
    if (args_cli.shop_smoke_steps < 0 or args_cli.shop_detect_every < 1
            or not 0 < args_cli.shop_conf <= 1):
        parser.error("Invalid SHOP smoke steps, detection interval, or confidence")
elif args_cli.shop_smoke_steps or args_cli.shop_round_trip:
    parser.error("--shop_smoke_steps and --shop_round_trip require --shop_mission")

# always enable cameras to record video
if args_cli.video or args_cli.shop_mission:
    args_cli.enable_cameras = True

# clear out sys.argv for Hydra
sys.argv = [sys.argv[0]] + hydra_args

# launch omniverse app
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

"""Check for minimum supported RSL-RL version."""

import importlib.metadata as metadata
import platform

from packaging import version

# for distributed training, check minimum supported rsl-rl version
RSL_RL_VERSION = "2.3.1"
installed_version = metadata.version("rsl-rl-lib")
if args_cli.distributed and version.parse(installed_version) < version.parse(RSL_RL_VERSION):
    if platform.system() == "Windows":
        cmd = [r".\isaaclab.bat", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    else:
        cmd = ["./isaaclab.sh", "-p", "-m", "pip", "install", f"rsl-rl-lib=={RSL_RL_VERSION}"]
    print(
        f"Please install the correct version of RSL-RL.\nExisting version is: '{installed_version}'"
        f" and required version is: '{RSL_RL_VERSION}'.\nTo install the correct version, run:"
        f"\n\n\t{' '.join(cmd)}\n"
    )
    exit(1)

"""Rest everything follows."""

import gymnasium as gym
import inspect
import os
import shutil
import torch
from datetime import datetime

from rsl_rl.runners import OnPolicyRunner  # TODO: Consider printing the experiment name in the terminal.

import isaaclab_tasks  # noqa: F401
from isaaclab.envs import (
    DirectMARLEnv,
    DirectMARLEnvCfg,
    DirectRLEnvCfg,
    ManagerBasedRLEnvCfg,
    multi_agent_to_single_agent,
)
from isaaclab.utils.dict import print_dict
from isaaclab.utils.assets import retrieve_file_path
from isaaclab.utils.io import dump_yaml
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlVecEnvWrapper
from isaaclab_tasks.utils import get_checkpoint_path
from isaaclab_tasks.utils.hydra import hydra_task_config

import unitree_rl_lab.tasks  # noqa: F401
from unitree_rl_lab.utils.export_deploy_cfg import export_deploy_cfg

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.backends.cudnn.deterministic = False
torch.backends.cudnn.benchmark = False


def load_pickup_trace(path):
    with path.open(encoding="utf-8") as file:
        trace = json.load(file)
    try:
        dt = float(trace["dt"])
        samples = torch.as_tensor(trace["samples"], dtype=torch.float32)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Invalid pickup trace: {path}") from error
    if (
        not math.isfinite(dt) or dt <= 0
        or samples.ndim != 2 or samples.shape[0] < 2 or samples.shape[1] != 8
        or not torch.isfinite(samples).all()
        or not ((samples[:, 7] >= 0) & (samples[:, 7] <= 1)).all()
    ):
        raise ValueError(f"Pickup trace needs a positive timestep and finite rows of 7 arm targets plus finger closure: {path}")
    return {"dt": dt, "samples": samples.tolist()}


@hydra_task_config(args_cli.task, "rsl_rl_cfg_entry_point")
def main(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg | DirectMARLEnvCfg, agent_cfg: RslRlOnPolicyRunnerCfg):
    """Train with RSL-RL agent."""
    # override configurations with non-hydra CLI arguments
    agent_cfg = cli_args.update_rsl_rl_cfg(agent_cfg, args_cli)
    env_cfg.scene.num_envs = args_cli.num_envs if args_cli.num_envs is not None else env_cfg.scene.num_envs
    agent_cfg.max_iterations = (
        args_cli.max_iterations if args_cli.max_iterations is not None else agent_cfg.max_iterations
    )

    # set the environment seed
    # note: certain randomizations occur in the environment initialization so we set the seed here
    env_cfg.seed = agent_cfg.seed
    env_cfg.sim.device = args_cli.device if args_cli.device is not None else env_cfg.sim.device

    # multi-gpu training configuration
    if args_cli.distributed:
        env_cfg.sim.device = f"cuda:{app_launcher.local_rank}"
        agent_cfg.device = f"cuda:{app_launcher.local_rank}"

        # set seed to have diversity in different threads
        seed = agent_cfg.seed + app_launcher.local_rank
        env_cfg.seed = seed
        agent_cfg.seed = seed

    # specify directory for logging experiments
    log_root_path = os.path.join("logs", "rsl_rl", agent_cfg.experiment_name)
    log_root_path = os.path.abspath(log_root_path)
    print(f"[INFO] Logging experiment in directory: {log_root_path}")
    # specify directory for logging runs: {time-stamp}_{run_name}
    log_dir = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    # This way, the Ray Tune workflow can extract experiment name.
    print(f"Exact experiment name requested from command line: {log_dir}")
    if agent_cfg.run_name:
        log_dir += f"_{agent_cfg.run_name}"
    log_dir = os.path.join(log_root_path, log_dir)

    if args_cli.shop_mission:
        from shop_mission import ShopMission, configure_mission, smoke_rollout

        if args_cli.num_envs is None:
            env_cfg.scene.num_envs = 1 if args_cli.shop_smoke_steps else 8
        resume_path = retrieve_file_path(args_cli.checkpoint)
        arm_urdf = configure_mission(
            env_cfg, resume_path, args_cli.inspire_urdf, walk_only=not args_cli.shop_round_trip,
        )
        if args_cli.shop_round_trip:
            # Keep round-trip rewards relevant over several seconds of control ticks.
            agent_cfg.algorithm.gamma = 0.997
    elif args_cli.pickup_balance:
        resume_path = retrieve_file_path(args_cli.checkpoint)
        env_cfg.enable_inspire(
            args_cli.inspire_urdf,
            resume_path,
            balance_trace=load_pickup_trace(args_cli.pickup_trace),
            drift_weight=args_cli.pickup_drift_weight,
        )
    elif agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        resume_path = get_checkpoint_path(log_root_path, agent_cfg.load_run, agent_cfg.load_checkpoint)

    # create isaac environment
    env = gym.make(args_cli.task, cfg=env_cfg, render_mode="rgb_array" if args_cli.video else None)
    if args_cli.shop_mission:
        mission = ShopMission(
            env.unwrapped, arm_urdf,
            args_cli.shop_yolo_model, args_cli.shop_conf, args_cli.shop_detect_every,
            walk_only=not args_cli.shop_round_trip,
        )
        env.unwrapped.shop_mission = mission

    # convert to single-agent instance if required by the RL algorithm
    if isinstance(env.unwrapped, DirectMARLEnv):
        env = multi_agent_to_single_agent(env)

    # wrap for video recording
    if args_cli.video:
        video_kwargs = {
            "video_folder": os.path.join(log_dir, "videos", "train"),
            "step_trigger": lambda step: step % args_cli.video_interval == 0,
            "video_length": args_cli.video_length,
            "disable_logger": True,
        }
        print("[INFO] Recording videos during training.")
        print_dict(video_kwargs, nesting=4)
        env = gym.wrappers.RecordVideo(env, **video_kwargs)

    # wrap around environment for rsl-rl
    env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)

    # create runner from rsl-rl
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=log_dir, device=agent_cfg.device)
    # write git state to logs
    runner.add_git_repo_to_log(__file__)
    # load the checkpoint
    if args_cli.shop_mission:
        print(f"[SHOP] Warm-starting weights from: {resume_path}")
        runner.load(resume_path, load_optimizer=False)
        if args_cli.shop_smoke_steps:
            try:
                smoke_rollout(env, runner, mission, args_cli.shop_smoke_steps)
            finally:
                env.close()
            return
    elif args_cli.pickup_balance or agent_cfg.resume or agent_cfg.algorithm.class_name == "Distillation":
        print(f"[INFO]: Loading model checkpoint from: {resume_path}")
        # load previously trained model
        runner.load(resume_path)

    # dump the configuration into log-directory
    dump_yaml(os.path.join(log_dir, "params", "env.yaml"), env_cfg)
    dump_yaml(os.path.join(log_dir, "params", "agent.yaml"), agent_cfg)
    if not (args_cli.pickup_balance or args_cli.shop_mission):
        export_deploy_cfg(env.unwrapped, log_dir)
    # copy the environment configuration file to the log directory
    shutil.copy(
        inspect.getfile(env_cfg.__class__),
        os.path.join(log_dir, "params", os.path.basename(inspect.getfile(env_cfg.__class__))),
    )

    # run training
    runner.learn(num_learning_iterations=agent_cfg.max_iterations, init_at_random_ep_len=not args_cli.shop_round_trip)

    # close the simulator
    env.close()


if __name__ == "__main__":
    # run the main function
    main()
    # close sim app
    simulation_app.close()
