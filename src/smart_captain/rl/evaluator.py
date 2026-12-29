"""Evaluation helpers for the restructured RL/MPC skill layer."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class EvaluationSummary:
    """Serializable evaluation result."""

    skill: str
    episode_count: int
    mean_reward: float
    success_rate: float = 0.0
    mean_steps: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Convert the summary to a JSON-serializable dictionary."""
        return asdict(self)


def evaluate_policy_episodes(
    *,
    skill: str,
    env: Any,
    policy: Any,
    episodes: int = 5,
    max_steps: int | None = None,
    deterministic: bool = True,
) -> EvaluationSummary:
    """在指定环境上运行多个评估回合并返回汇总指标。"""
    if episodes <= 0:
        raise ValueError("episodes must be a positive integer")

    episode_rewards: list[float] = []
    episode_steps: list[int] = []
    successes = 0
    collisions = 0

    for _ in range(episodes):
        reset_result = env.reset()
        obs = reset_result[0] if isinstance(reset_result, tuple) else reset_result
        done = False
        truncated = False
        total_reward = 0.0
        steps = 0
        last_info: dict[str, Any] = {}

        while not (done or truncated):
            action, _ = policy.predict(obs, deterministic=deterministic)
            step_result = env.step(action)
            if len(step_result) == 5:
                obs, reward, done, truncated, last_info = step_result
            else:
                obs, reward, done, last_info = step_result
                truncated = False
            total_reward += float(reward)
            steps += 1
            if max_steps is not None and steps >= max_steps:
                truncated = True
                break

        episode_rewards.append(total_reward)
        episode_steps.append(steps)
        if bool(last_info.get("goal_reached", getattr(env, "goal_reached", False))):
            successes += 1
        if bool(last_info.get("collision", getattr(env, "collision", False))):
            collisions += 1

    mean_reward = sum(episode_rewards) / len(episode_rewards)
    mean_steps = sum(episode_steps) / len(episode_steps)
    return EvaluationSummary(
        skill=skill,
        episode_count=episodes,
        mean_reward=mean_reward,
        success_rate=successes / episodes,
        mean_steps=mean_steps,
        metadata={
            "episode_rewards": episode_rewards,
            "episode_steps": episode_steps,
            "success_count": successes,
            "collision_count": collisions,
            "max_steps": max_steps,
        },
    )


__all__ = ["EvaluationSummary", "evaluate_policy_episodes"]
