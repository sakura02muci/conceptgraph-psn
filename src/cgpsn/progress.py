"""Track navigation against a fixed observed goal, independently of lookahead."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
from typing import Sequence


def distance_xy(a: Sequence[float], b: Sequence[float]) -> float:
    return math.hypot(float(a[0]) - float(b[0]), float(a[1]) - float(b[1]))


@dataclass
class GoalProgress:
    anchor: list[float]
    best_distance_m: float
    previous_pose: list[float]
    positions: deque = field(default_factory=lambda: deque(maxlen=8))
    actions_without_progress: int = 0
    translations_without_progress: int = 0
    total_actions: int = 0
    unproductive_skills: int = 0
    idle_skills: int = 0
    stall_reason: str | None = None


class NavigationProgress:
    """Bound detours and detect returns to old poses across skill invocations.

    Anchors stay fixed for each goal ID even when map centroids or intermediate
    waypoints change. Repeated detections are not independent navigation progress.
    A stalled goal can be restarted only after the memory's cooldown permits it.
    """

    def __init__(self, improvement_m: float = .15, detour_actions: int = 12,
                 max_goal_actions: int | None = None, max_unproductive_skills: int | None = None,
                 max_idle_skills: int | None = None, three_dimensional: bool = False):
        self.improvement_m = improvement_m
        self.detour_actions = detour_actions
        self.max_goal_actions = max_goal_actions
        self.max_unproductive_skills = max_unproductive_skills
        self.max_idle_skills = max_idle_skills
        self.distance = math.dist if three_dimensional else distance_xy
        self.goals: dict[str, GoalProgress] = {}
        self.active_key: str | None = None

    def begin(self, key: str, anchor: Sequence[float], pose: Sequence[float]) -> None:
        self.active_key = key
        if key not in self.goals or self.goals[key].stall_reason:
            self.goals[key] = GoalProgress(list(anchor), self.distance(anchor, pose), list(pose))
            self.goals[key].positions.append(list(pose))
        else:
            self.goals[key].previous_pose = list(pose)

    def record(self, pose: Sequence[float]) -> dict:
        if self.active_key is None:
            return {}
        goal = self.goals[self.active_key]
        distance = self.distance(goal.anchor, pose)
        signed_progress = self.distance(goal.anchor, goal.previous_pose) - distance
        moved = self.distance(goal.previous_pose, pose) >= .10
        goal.previous_pose = list(pose)
        goal.actions_without_progress += 1
        goal.total_actions += 1
        goal.translations_without_progress += int(moved)
        if distance <= goal.best_distance_m - self.improvement_m:
            goal.best_distance_m = distance
            goal.actions_without_progress = 0
            goal.translations_without_progress = 0
        if moved:
            goal.positions.append(list(pose))
            repeats = sum(self.distance(old, pose) < .12 for old in goal.positions)
            if repeats >= 3 and goal.translations_without_progress >= 4:
                goal.stall_reason = "navigation_oscillation"
        if goal.actions_without_progress >= self.detour_actions:
            goal.stall_reason = goal.stall_reason or "navigation_stalled"
        if self.max_goal_actions is not None and goal.total_actions >= self.max_goal_actions:
            goal.stall_reason = goal.stall_reason or "navigation_goal_budget"
        return {
            "goal_key": self.active_key, "anchor": goal.anchor,
            "signed_progress_m": round(signed_progress, 4),
            "best_distance_m": round(goal.best_distance_m, 4),
            "actions_without_progress": goal.actions_without_progress,
            "goal_actions": goal.total_actions,
            "unproductive_skills": goal.unproductive_skills,
            "stall_reason": goal.stall_reason,
        }

    def finish_skill(self, reason: str, *, actions_executed: int | None = None,
                     goal_reached: bool = True) -> str:
        if self.active_key is None:
            return reason
        goal = self.goals[self.active_key]
        if actions_executed is not None:
            goal.idle_skills = goal.idle_skills + 1 if actions_executed == 0 and not goal_reached else 0
            if self.max_idle_skills is not None and goal.idle_skills >= self.max_idle_skills:
                goal.stall_reason = goal.stall_reason or "navigation_noop"
        if reason in {"partial_progress", "arrived", "simulator_success"}:
            goal.unproductive_skills = 0
        elif reason == "escape_progress":
            goal.unproductive_skills += 1
        if self.max_unproductive_skills is not None and goal.unproductive_skills >= self.max_unproductive_skills:
            goal.stall_reason = goal.stall_reason or "navigation_recovery_exhausted"
        return goal.stall_reason or reason

    @property
    def stall_reason(self) -> str | None:
        return self.goals[self.active_key].stall_reason if self.active_key else None


def navigation_reward(signed_progress_m: float, *, collision: bool = False,
                      collision_penalty: float = .1, action_cost: float = .01) -> float:
    """A return journey cancels its outbound progress and still costs actions."""
    return float(signed_progress_m) - action_cost - collision_penalty * float(collision)
