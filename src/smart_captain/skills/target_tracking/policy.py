"""MPC policy wrapper for the target-tracking skill."""

from __future__ import annotations

from smart_captain.skills.target_tracking.config import MPC_CONFIG
from smart_captain.skills.target_tracking.mpc_controller import AUV_MPC


class TargetTrackingPolicy:
    """Wrap `AUV_MPC` behind the uniform `(action, state)` policy interface."""

    def __init__(self, config=None):
        self.controller = AUV_MPC(config or MPC_CONFIG)

    def predict(self, observation, state=None, deterministic: bool = True):
        del deterministic
        action = self.controller.predict(observation)
        return action, state