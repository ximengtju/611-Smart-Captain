"""Training entrypoint for the Task1 navigation skill."""

from __future__ import annotations

import argparse
import copy
import inspect
import sys
from pathlib import Path
from typing import Any

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from smart_captain.simulation.defaults import DEFAULT_ENV_CONFIG
from smart_captain.skills.navigation.config import DEFAULT_HYPER_PARAMS, TASK1_SAC_HYPER_PARAMS


DEFAULT_ALGORITHM = "sac"
DEFAULT_TOTAL_TIMESTEPS = 4_000_000
DEFAULT_SAVE_INTERVAL = 10_000
DEFAULT_GYM_ID = "task1-v0"


def make_env(env_config: dict[str, Any] | None = None):
    """Create a Task1 navigation environment."""
    from smart_captain.skills.navigation.env import NavigationEnv

    return NavigationEnv(env_config=env_config or copy.deepcopy(DEFAULT_ENV_CONFIG))


def next_run_dir(base_dir: str | Path, prefix: str = "task1-v0_SAC") -> Path:
    """Return the next numbered run directory, e.g. `task1-v0_SAC_10`."""
    base_path = Path(base_dir)
    base_path.mkdir(parents=True, exist_ok=True)

    run_nums: list[int] = []
    for directory in base_path.iterdir():
        if not directory.is_dir() or not directory.name.startswith(f"{prefix}_"):
            continue
        try:
            run_nums.append(int(directory.name.rsplit("_", 1)[1]))
        except ValueError:
            continue

    next_num = max(run_nums, default=0) + 1
    return base_path / f"{prefix}_{next_num}"


def _filter_model_kwargs(model_cls, hyper_params: dict[str, Any]) -> dict[str, Any]:
    valid_params = set(inspect.signature(model_cls.__init__).parameters) - {"self"}
    return {key: value for key, value in hyper_params.items() if key in valid_params}


def train(
    total_timesteps: int = DEFAULT_TOTAL_TIMESTEPS,
    timesteps_per_save: int = DEFAULT_SAVE_INTERVAL,
    env_config: dict[str, Any] | None = None,
    hyper_params: dict[str, Any] | None = None,
    run_dir: str | Path | None = None,
    model_load_path: str | Path | None = None,
    tb_log_name: str | None = None,
    progress_bar: bool = False,
    device: str | None = None,
):
    """Train Task1 navigation with SAC and periodic checkpoint saves."""
    from stable_baselines3 import SAC

    used_config = copy.deepcopy(env_config or DEFAULT_ENV_CONFIG)
    output_dir = (
        Path(run_dir)
        if run_dir is not None
        else next_run_dir(Path("outputs") / "logs" / "navigation")
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    used_config["save_path_folder"] = str(output_dir)

    env = make_env(used_config)
    tensorboard_log = output_dir / "tensorboard"
    params = copy.deepcopy(hyper_params or TASK1_SAC_HYPER_PARAMS)
    params["tensorboard_log"] = str(tensorboard_log)
    if device is not None:
        params["device"] = device

    try:
        if model_load_path is None:
            model = SAC("MlpPolicy", env, **_filter_model_kwargs(SAC, params))
        else:
            load_kwargs = {}
            if device is not None:
                load_kwargs["device"] = device
            model = SAC.load(str(model_load_path), env=env, **load_kwargs)
            model.tensorboard_log = str(tensorboard_log)

        trained_steps = 0
        checkpoint_base = output_dir / "task1-v0_SAC"
        tb_name = tb_log_name or output_dir.name

        while trained_steps < total_timesteps:
            learn_steps = min(timesteps_per_save, total_timesteps - trained_steps)
            model.learn(
                total_timesteps=learn_steps,
                reset_num_timesteps=False,
                tb_log_name=tb_name,
                progress_bar=progress_bar,
            )
            trained_steps += learn_steps
            checkpoint_path = f"{checkpoint_base}_{model.num_timesteps}"
            model.save(checkpoint_path)
            model.save_replay_buffer(checkpoint_path)

        return model
    finally:
        if hasattr(env, "close"):
            env.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the Task1 navigation skill.")
    parser.add_argument("--total-timesteps", type=int, default=DEFAULT_TOTAL_TIMESTEPS)
    parser.add_argument("--save-interval", type=int, default=DEFAULT_SAVE_INTERVAL)
    parser.add_argument("--run-dir", default=None)
    parser.add_argument("--model-load-path", default=None)
    parser.add_argument("--tb-log-name", default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--progress-bar", action="store_true")
    args = parser.parse_args()

    train(
        total_timesteps=args.total_timesteps,
        timesteps_per_save=args.save_interval,
        run_dir=args.run_dir,
        model_load_path=args.model_load_path,
        tb_log_name=args.tb_log_name,
        progress_bar=args.progress_bar,
        device=args.device,
    )


if __name__ == "__main__":
    main()


__all__ = [
    "DEFAULT_ALGORITHM",
    "DEFAULT_GYM_ID",
    "DEFAULT_HYPER_PARAMS",
    "DEFAULT_SAVE_INTERVAL",
    "DEFAULT_TOTAL_TIMESTEPS",
    "make_env",
    "next_run_dir",
    "train",
]
