"""Progress evaluator for the MPC target-tracking skill."""

from __future__ import annotations

from smart_captain.orchestration.feedback import (
    FeedbackSnapshot,
    ProgressStatus,
    TaskProgress,
)


class TargetTrackingEvaluator:
    """Evaluate MPC trajectory tracking status with collision-recovery awareness."""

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
        tracking_pos_error = feedback.info.get("tracking_position_error")

        if collision_recovery_failed:
            status = ProgressStatus.FAILED
            reason = "target_tracking_collision_recovery_failed"
        elif collision_recovery_active:
            status = ProgressStatus.RUNNING
            reason = "target_tracking_collision_recovery_active"
        elif feedback.collision or feedback.truncated:
            status = ProgressStatus.FAILED
            reason = "target_tracking_terminal_failure"
        elif feedback.goal_reached:
            status = ProgressStatus.SUCCEEDED
            reason = "target_tracking_goal_reached"
        elif feedback.done:
            status = ProgressStatus.FAILED
            reason = "target_tracking_terminal_without_goal"
        else:
            status = ProgressStatus.RUNNING
            reason = "target_tracking_running"

        metrics = {
            "done": feedback.done,
            "truncated": feedback.truncated,
            "collision": feedback.collision,
            "goal_reached": feedback.goal_reached,
            "distance_to_goal": feedback.distance_to_goal,
            "tracking_position_error": tracking_pos_error,
            "collision_recovery_active": collision_recovery_active,
            "collision_recovery_failed": collision_recovery_failed,
        }
        return TaskProgress(
            subtask_id=subtask.id,
            skill=subtask.skill,
            status=status,
            reason=reason,
            confidence=0.8 if tracking_pos_error is not None else 0.6,
            metrics=metrics,
            world_state_delta={
                "skills": {
                    subtask.skill: {
                        "status": status.value,
                        "status_reason": reason,
                        "tracking_position_error": tracking_pos_error,
                        "collision_recovery_active": collision_recovery_active,
                        "collision_recovery_failed": collision_recovery_failed,
                    }
                }
            },
        )
