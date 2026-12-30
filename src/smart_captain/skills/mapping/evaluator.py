"""Progress evaluator for the circular mapping skill."""

from __future__ import annotations

from smart_captain.orchestration.feedback import (
    FeedbackSnapshot,
    ProgressStatus,
    TaskProgress,
)


class MappingEvaluator:
    """评估圆周测绘覆盖率与轨道跟踪误差。"""

    def evaluate(self, *, subtask, context, feedback: FeedbackSnapshot) -> TaskProgress:
        env_state = context.world_state.get("environment", {})
        collision_recovery_active = bool(
            getattr(
                feedback,
                "collision_recovery_active",
                env_state.get("collision_recovery_active", False),
            )
        )
        collision_recovery_failed = bool(
            getattr(
                feedback,
                "collision_recovery_failed",
                env_state.get("collision_recovery_failed", False),
            )
        )
        coverage_ratio = float(feedback.info.get("coverage_ratio", 0.0))
        orbit_radius_error = feedback.info.get("orbit_radius_error")

        if collision_recovery_failed:
            status = ProgressStatus.FAILED
            reason = "mapping_collision_recovery_failed"
        elif collision_recovery_active:
            status = ProgressStatus.RUNNING
            reason = "mapping_collision_recovery_active"
        elif feedback.collision or feedback.truncated:
            status = ProgressStatus.FAILED
            reason = "mapping_terminal_failure"
        elif feedback.goal_reached:
            status = ProgressStatus.SUCCEEDED
            reason = "mapping_coverage_reached"
        elif feedback.done:
            status = ProgressStatus.FAILED
            reason = "mapping_terminal_without_coverage"
        else:
            status = ProgressStatus.RUNNING
            reason = "mapping_orbiting"

        return TaskProgress(
            subtask_id=subtask.id,
            skill=subtask.skill,
            status=status,
            reason=reason,
            confidence=0.9 if feedback.goal_reached else 0.75,
            metrics={
                "coverage_ratio": coverage_ratio,
                "orbit_radius_error": orbit_radius_error,
                "done": feedback.done,
                "truncated": feedback.truncated,
                "collision": feedback.collision,
            },
            world_state_delta={
                "skills": {
                    subtask.skill: {
                        "status": status.value,
                        "status_reason": reason,
                        "coverage_ratio": coverage_ratio,
                        "orbit_radius_error": orbit_radius_error,
                    }
                }
            },
        )


__all__ = ["MappingEvaluator"]
