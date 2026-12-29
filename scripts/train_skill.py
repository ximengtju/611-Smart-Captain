"""统一技能训练入口 CLI。

示例：
    python scripts/train_skill.py --skill navigation --total-timesteps 100000 --device auto
    python scripts/train_skill.py --skill obstacle_avoidance --run-dir outputs/logs/oa_run1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


TRAINABLE_SKILLS = ("navigation", "obstacle_avoidance")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train a Smart Captain RL skill.")
    parser.add_argument(
        "--skill",
        choices=TRAINABLE_SKILLS,
        default="navigation",
        help="Skill to train.",
    )
    parser.add_argument(
        "--total-timesteps",
        type=int,
        default=None,
        help="Total timesteps to train (defaults to each skill's default).",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=None,
        help="Checkpoint save interval in timesteps.",
    )
    parser.add_argument(
        "--run-dir",
        default=None,
        help="Output directory for checkpoints and TensorBoard logs (defaults to outputs/logs/...).",
    )
    parser.add_argument(
        "--model-load-path",
        default=None,
        help="Optional existing checkpoint (.zip) path to resume training from.",
    )
    parser.add_argument(
        "--tb-log-name",
        default=None,
        help="Optional TensorBoard run name.",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device passed to Stable Baselines3 (e.g. auto, cpu, cuda:0).",
    )
    parser.add_argument(
        "--progress-bar",
        action="store_true",
        help="Display Stable Baselines3 progress bar during training.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved training configuration without starting HoloOcean.",
    )
    args = parser.parse_args(argv)

    if args.skill == "navigation":
        from smart_captain.skills.navigation import train as skill_train
    else:
        from smart_captain.skills.obstacle_avoidance import train as skill_train

    total_timesteps = args.total_timesteps or skill_train.DEFAULT_TOTAL_TIMESTEPS
    save_interval = args.save_interval or skill_train.DEFAULT_SAVE_INTERVAL

    resolved = {
        "skill": args.skill,
        "algorithm": skill_train.DEFAULT_ALGORITHM,
        "total_timesteps": total_timesteps,
        "save_interval": save_interval,
        "run_dir": args.run_dir,
        "model_load_path": args.model_load_path,
        "tb_log_name": args.tb_log_name,
        "device": args.device,
        "progress_bar": args.progress_bar,
    }
    if args.dry_run:
        print(json.dumps(resolved, ensure_ascii=False, indent=2))
        return

    skill_train.train(
        total_timesteps=total_timesteps,
        timesteps_per_save=save_interval,
        run_dir=args.run_dir,
        model_load_path=args.model_load_path,
        tb_log_name=args.tb_log_name,
        progress_bar=args.progress_bar,
        device=args.device,
    )


if __name__ == "__main__":
    main()
