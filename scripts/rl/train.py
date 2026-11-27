"""Train an RSL-RL agent (PPO) on WofostEnv.

The env is built from a wofost_gym YAML config (``wofost_gym.load_config``; e.g. the files in
``_config/_env_config``) with optional OmegaConf dotlist overrides given as extra arguments, and
wrapped in ``wofost_gym.rsl_rl_env.RslRlVecEnv`` (rsl_rl VecEnv interface, autoreset into random
years). The RSL-RL runner reads ``train_cfg`` from the rl config (``_config/_rl_config``).
Configs and checkpoints go to ``<log_dir>/<timestamp>/``.

Examples::

    python scripts/rl/train.py                                      # default env + PPO configs
    python scripts/rl/train.py n_envs=256 device=cuda intervention_interval=7
    python scripts/rl/train.py --env_config _config/_env_config/snomin_layered.yaml n_envs=64 \\
        --rl_overrides train_cfg.algorithm.learning_rate=1e-4 train_cfg.num_steps_per_env=64
"""

from __future__ import annotations

import argparse
import os
from datetime import datetime
from pathlib import Path

import torch
import yaml
from omegaconf import OmegaConf
from rsl_rl.runners.on_policy_runner import OnPolicyRunner
from wofost_gym import WofostEnv, config_to_dict, load_config
from wofost_gym.rsl_rl_env import RslRlVecEnv

ROOT = Path(__file__).resolve().parents[2]  # CropBench


def load_rl_config(rsl_config_path: str, overrides=()) -> dict:
    """Load an RSL-RL yaml config (expects a top-level ``train_cfg`` key), with optional OmegaConf
    dotlist overrides such as ``["train_cfg.algorithm.learning_rate=1e-4"]``."""
    conf = OmegaConf.load(rsl_config_path)
    if overrides:
        conf = OmegaConf.merge(conf, OmegaConf.from_dotlist(list(overrides)))
    return OmegaConf.to_container(conf, resolve=True)


def build_env(env_config: str, overrides, log_dir: str, reward_scale: float = 1.0, seed: int | None = None):
    """WofostEnv from a wofost_gym YAML config + dotlist overrides, wrapped for rsl_rl. The resolved
    env config is saved to ``<log_dir>/configs/env_config.yaml`` (loadable with load_config)."""
    cfg = load_config(env_config, overrides)
    os.makedirs(f"{log_dir}/configs", exist_ok=True)
    with open(f"{log_dir}/configs/env_config.yaml", "w") as f:
        yaml.safe_dump(config_to_dict(cfg), f, sort_keys=False)
    return RslRlVecEnv(WofostEnv(cfg), randomize_years=True, reward_scale=reward_scale, seed=seed)


def build_runner_from_cfg(env, rl_config: dict, log_dir: str, device: str) -> OnPolicyRunner:
    """Construct a runner from an in-memory RSL-RL config dict (saved to the log dir)."""
    os.makedirs(f"{log_dir}/configs", exist_ok=True)
    with open(f"{log_dir}/configs/rl_config.yaml", "w") as f:
        yaml.safe_dump(rl_config, f, sort_keys=False)
    train_cfg = rl_config["train_cfg"]
    # the policy's action type follows the env's action space
    train_cfg["policy"]["action_type"] = "multi_discrete" if env.discrete else "continuous"
    return OnPolicyRunner(env, train_cfg, log_dir=log_dir, device=device)


def build_runner(env, rsl_config_path: str, log_dir: str, device: str, overrides=()) -> OnPolicyRunner:
    """Construct a runner using the rsl_rl train config at ``rsl_config_path``."""
    return build_runner_from_cfg(env, load_rl_config(rsl_config_path, overrides), log_dir=log_dir, device=device)


def main():
    parser = argparse.ArgumentParser(
        description="Train an RSL-RL agent on WofostEnv. Extra arguments are OmegaConf dotlist "
        "overrides of the env config, e.g. n_envs=256 device=cuda action.mode=discrete.",
        epilog=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--env_config",
        type=str,
        default=str(ROOT / "_config/_env_config/default.yaml"),
        help="Path to the wofost_gym env YAML config.",
    )
    parser.add_argument(
        "--rl_config",
        type=str,
        default=str(ROOT / "_config/_rl_config/rsl_config.yaml"),
        help="Path to the rsl_rl yaml (top-level train_cfg).",
    )
    parser.add_argument("--rl_overrides", nargs="*", default=[], help="dotlist overrides of the rl config")
    parser.add_argument("--num_iterations", type=int, default=5000)
    parser.add_argument("--log_dir", type=str, default="exp")
    parser.add_argument("--device", type=str, default="cuda", help="device of the policy / PPO update")
    parser.add_argument(
        "--reward_scale",
        type=float,
        default=1e-3,
        help="reward multiplier (default 1e-3: the default reward is kg/ha of yield, i.e. t/ha)",
    )
    parser.add_argument("--seed", type=int, default=None, help="torch seed (default: train_cfg.seed)")
    args, env_overrides = parser.parse_known_args()
    bad = [a for a in env_overrides if a.startswith("-") or "=" not in a]
    if bad:
        parser.error(f"unrecognized arguments {bad}; env overrides must look like key=value")

    rl_config = load_rl_config(args.rl_config, args.rl_overrides)
    seed = args.seed if args.seed is not None else rl_config["train_cfg"].get("seed")
    if seed is not None:
        torch.manual_seed(seed)

    log_dir = f"{args.log_dir}/{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    env = build_env(args.env_config, env_overrides, log_dir, reward_scale=args.reward_scale, seed=seed)
    print(
        f"[INFO][RL] Built environment: {env.num_envs} envs on {env.device}, {env.num_actions} actions "
        f"({'discrete: ' + ', '.join(env.env.action_names) if env.discrete else 'continuous'}), "
        f"max episode length {env.max_episode_length} steps"
    )
    runner = build_runner_from_cfg(env, rl_config, log_dir=log_dir, device=args.device)
    print(f"[INFO][RL] Built runner. Starting training... (logs: {log_dir})")
    runner.learn(num_learning_iterations=args.num_iterations)


if __name__ == "__main__":
    main()
