"""Progress evaluator for the search skill."""

from __future__ import annotations

from smart_captain.orchestration.feedback import (
    FeedbackSnapshot,
    ProgressStatus,
    TaskProgress,
)


class SearchEvaluator:
    """评估区域搜索进度，并在发现可疑目标时将其坐标写入 `world_state.mission.detected_target`。"""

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
        target_detected = bool(feedback.info.get("target_detected", False))
        detected_target = feedback.info.get("detected_target")
        dist_candidate = feedback.info.get("distance_to_target_candidate")

        if collision_recovery_failed:
            status = ProgressStatus.FAILED
            reason = "search_collision_recovery_failed"
        elif collision_recovery_active:
            status = ProgressStatus.RUNNING
            reason = "search_collision_recovery_active"
        elif feedback.collision or feedback.truncated:
            status = ProgressStatus.FAILED
            reason = "search_terminal_failure"
        elif target_detected or feedback.goal_reached:
            status = ProgressStatus.SUCCEEDED
            reason = "search_target_detected"
        elif feedback.done:
            status = ProgressStatus.FAILED
            reason = "search_completed_without_detection"
        else:
            status = ProgressStatus.RUNNING
            reason = "search_sweeping"

        world_delta = {
            "skills": {
                subtask.skill: {
                    "status": status.value,
                    "status_reason": reason,
                    "target_detected": target_detected,
                    "distance_to_target_candidate": dist_candidate,
                }
            }
        }
        if detected_target is not None:
            detected_list = [float(v) for v in detected_target]
            world_delta["mission"] = {"detected_target": detected_list}
            world_delta["skills"][subtask.skill]["detected_target"] = detected_list

        return TaskProgress(
            subtask_id=subtask.id,
            skill=subtask.skill,
            status=status,
            reason=reason,
            confidence=0.9 if target_detected else 0.7,
            metrics={
                "target_detected": target_detected,
                "distance_to_target_candidate": dist_candidate,
                "done": feedback.done,
                "truncated": feedback.truncated,
                "collision": feedback.collision,
            },
            world_state_delta=world_delta,
        )


__all__ = ["SearchEvaluator"]
