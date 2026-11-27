"""Evidence and per-episode limits for vertical search and progress recovery."""

from dataclasses import dataclass, field
import math

import numpy as np

from .active_navigation import motion_evidence
from .camera_rig import camera_offsets_body


_ROUTE_FAILURES = {
    "no_connected_route", "navigation_noop", "navigation_stalled",
    "navigation_oscillation", "navigation_goal_budget", "navigation_recovery_exhausted",
    "blocked", "first_step_blocked", "no_executable_first_step", "no_route",
    "swept_volume_blocked", "local_sweep_blocked", "execution_corridor_unavailable",
    "vertical_gap_requires_replan", "no_progress", "depth_unknown_or_insufficient",
}


@dataclass
class RecoveryMonitor:
    failures: int = 0
    attempts: int = 0

    def observe(self, reason: str, *, reached: bool, moved_m: float, new_evidence: bool) -> bool:
        """Count fruitless navigation calls, including turns without translation."""
        stalled = reason in _ROUTE_FAILURES
        if new_evidence or (not stalled and (reached or moved_m >= .10)):
            self.failures = 0
            return False
        self.failures += 1
        return self.failures >= 2 or reason in {"navigation_noop", "navigation_stalled", "navigation_oscillation"}

    def consume(self) -> None:
        self.attempts += 1
        self.failures = 0


@dataclass
class VerticalSearch:
    attempted: list[tuple[list[float], str]] = field(default_factory=list)
    visited: list[list[float]] = field(default_factory=list)
    calls: int = 0

    def choose(self, raw, pose, *, preferred=None, max_step_m=.25, reserve_m=1.75,
               radius_m=.65, use_up=False):
        """Preview directions without consuming an attempt."""
        options, checks = [], []
        for action, sign in (("ascend", -1), ("descend", 1)):
            if preferred and action != preferred:
                continue
            if action == "ascend" and not use_up:
                checks.append({"action": action, "reason": "up_camera_unavailable"})
                continue
            if action == "descend" and not np.allclose(camera_offsets_body(raw)[3], 0., atol=1e-6):
                checks.append({"action": action, "reason": "down_camera_offset_unsupported"})
                continue
            if any(old_action == action and math.dist(old_pose, pose) < .12
                   for old_pose, old_action in self.attempted):
                checks.append({"action": action, "reason": "direction_already_attempted_here"})
                continue
            evidence = motion_evidence(raw, action, radius_m=radius_m, vertical_reserve_m=reserve_m)
            check = dict(evidence)
            checks.append(check)
            step = min(max_step_m, evidence["step_m"])
            if step < .10:
                continue
            if evidence.get("usable_fraction", 0.) < .95:
                check["reason"] = "insufficient_vertical_coverage"
                continue
            endpoint = [*pose[:2], pose[2] + sign * step]
            if any(math.dist(old, endpoint) < .12 for old in [*self.visited, pose]):
                check["reason"] = "vertical_view_already_visited"
                continue
            options.append((step, check))
        return max(options, key=lambda item: item[0], default=None), checks

    def record_move(self, before, after, action):
        """Keep the actual traversed heights and reject unconfirmed altitude changes."""
        self.calls += 1
        self.attempted.append((list(before), action))
        self.visited.extend((list(before), list(after)))
        signed_delta = (after[2] - before[2]) * (-1 if action == "ascend" else 1)
        return signed_delta >= .10


@dataclass
class TargetAltitudeApproach:
    previous: tuple[int, list[float], list[float]] | None = None
    failed_at: list[float] | None = None
    steps: int = 0
    audit: list[dict] = field(default_factory=list)

    def propose(self, result, raw, pose, action_count, *, max_step_m, reserve_m, radius_m, use_up):
        center = result.get("measured_center") if result and result.get("verdict") == "matches" else None
        if (center is None or result.get("action_count") != action_count
                or not all(math.isfinite(value) for value in center)):
            self.previous = None
            return None
        previous = self.previous
        if previous and previous[0] == action_count:
            return None
        self.previous = (action_count, list(pose), list(center))
        gap = center[2] - pose[2]
        if math.dist(pose, center) <= 3. or abs(gap) < 1.:
            return None
        record = {"action_count": action_count, "center": list(center), "pose_before": list(pose),
                  "height_gap_before_m": abs(gap), "distance_before_m": math.dist(pose, center)}
        self.audit.append(record)
        if (not previous or action_count - previous[0] > 4 or math.dist(pose, previous[1]) < .10
                or math.dist(center, previous[2]) > .75):
            record["reason"] = "needs_two_consistent_views"
            return None
        if self.steps >= 8 or (self.failed_at is not None and math.dist(pose, self.failed_at) < .15):
            record["reason"] = "approach_step_budget" if self.steps >= 8 else "no_measured_progress_here"
            return None
        action = "descend" if gap > 0 else "ascend"
        record["action"] = action
        if action == "ascend" and not use_up:
            record["reason"] = "up_camera_unavailable"
            return None
        if action == "descend" and not np.allclose(camera_offsets_body(raw)[3], 0., atol=1e-6):
            record["reason"] = "down_camera_offset_unsupported"
            return None
        evidence = motion_evidence(raw, action, radius_m=radius_m, vertical_reserve_m=reserve_m)
        record["depth_evidence"] = evidence
        step = min(max_step_m, evidence["step_m"], abs(gap) - .75)
        if step < .10:
            record["reason"] = evidence["reason"]
            return None
        if evidence.get("usable_fraction", 0.) < .95 or evidence.get("measured_fraction", 0.) < .60:
            record["reason"] = "insufficient_measured_vertical_coverage"
            return None
        record["requested_step_m"] = step
        return action, step, record

    def record_move(self, record, pose, *, executed, collision):
        self.steps += int(executed)
        gap = abs(record["center"][2] - pose[2])
        distance = math.dist(pose, record["center"])
        progressed = (executed and not collision and record["height_gap_before_m"] - gap >= .10 - 1e-6
                      and record["distance_before_m"] > distance)
        reason = ("collision" if collision else "height_progress" if progressed else
                  "no_measured_height_progress" if executed else "action_blocked")
        record.update(executed=executed, pose_after=list(pose), height_gap_after_m=gap,
                      distance_after_m=distance, reason=reason)
        if not progressed:
            self.previous = None
            self.failed_at = list(pose)
        return progressed
