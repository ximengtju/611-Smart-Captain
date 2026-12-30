"""统一技能评估入口 CLI。

示例：
    python scripts/eval_skill.py --skill navigation --episodes 3 --max-steps 2000 --headless
    python scripts/eval_skill.py --skill target_tracking --episodes 1 --max-steps 200 --headless
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from smart_captain.orchestration.registry import (
    resolve_skill_env_class,
    resolve_skill_policy_class,
)
from smart_captain.rl.evaluator import evaluate_policy_episodes
from smart_captain.rl.model_store import ModelStore


EVALUABLE_SKILLS = ("navigation", "obstacle_avoidance", "target_tracking", "search", "mapping")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Evaluate a Smart Captain skill policy.")
    parser.add_argument(
        "--skill",
        choices=EVALUABLE_SKILLS,
        default="navigation",
        help="Skill to evaluate.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=3,
        help="Number of evaluation episodes.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=2000,
        help="Maximum steps per episode.",
    )
    parser.add_argument(
        "--model-path",
        default=None,
        help="Optional RL checkpoint override (ignored for MPC target_tracking).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device for RL policy inference.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run HoloOcean without opening viewport window.",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Optional JSON output file path.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved evaluation plan without launching simulator.",
    )
    args = parser.parse_args(argv)

    model_store = ModelStore()
    resolved_model_path = args.model_path
    if resolved_model_path is None and model_store.has(args.skill):
        resolved_model_path = str(model_store.get(args.skill).absolute_path)

    if args.dry_run:
        print(
            json.dumps(
                {
                    "skill": args.skill,
                    "episodes": args.episodes,
                    "max_steps": args.max_steps,
                    "model_path": resolved_model_path,
                    "device": args.device,
                    "show_viewport": not args.headless,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return

    from smart_captain.simulation.defaults import DEFAULT_ENV_CONFIG

    env_config = copy.deepcopy(DEFAULT_ENV_CONFIG)
    env_config["show_viewport"] = not args.headless
    env_cls = resolve_skill_env_class(args.skill)
    policy_cls = resolve_skill_policy_class(args.skill)

    env = env_cls(env_config=env_config, auv=None, train_mode=True)
    if args.skill in {"target_tracking", "search", "mapping"}:
        policy = policy_cls()
    else:
        policy = policy_cls(model_path=resolved_model_path, device=args.device)

    try:
        summary = evaluate_policy_episodes(
            skill=args.skill,
            env=env,
            policy=policy,
            episodes=args.episodes,
            max_steps=args.max_steps,
            deterministic=True,
        )
    finally:
        if hasattr(env, "close"):
            env.close()

    output_text = json.dumps(summary.to_dict(), ensure_ascii=False, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(output_text, encoding="utf-8")
        print(f"evaluation summary written to: {out_path}")
    else:
        print(output_text)


if __name__ == "__main__":
    main()
