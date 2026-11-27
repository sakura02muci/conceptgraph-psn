"""Hand-authored skill definitions and bounded, auditable evolution."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any


DEFAULT_COLLISION_PENALTY = 0.1


def outcome_reward(
    success: bool, collision: bool, *,
    collision_penalty: float = DEFAULT_COLLISION_PENALTY,
) -> float:
    """Score a skill outcome with success=+1 and a tunable collision cost."""
    penalty = float(collision_penalty)
    if not 0.0 <= penalty <= 1.0:
        raise ValueError("collision_penalty must be in [0, 1]")
    return float(bool(success)) - penalty * float(bool(collision))


@dataclass
class SkillProfile:
    skill_id: str
    description: str
    parameters: dict[str, float]
    min_parameters: dict[str, float]
    max_parameters: dict[str, float]
    action_sequence: list[dict[str, Any]] = field(default_factory=list)
    executions: int = 0
    successes: int = 0
    collisions: int = 0
    total_reward: float = 0.0
    version: int = 1

    @property
    def success_rate(self) -> float:
        return (self.successes + 1.0) / (self.executions + 2.0)

    def record(self, success: bool, collision: bool, reward: float) -> None:
        self.executions += 1
        self.successes += int(success)
        self.collisions += int(collision)
        self.total_reward += float(reward)


class SkillLibrary:
    """The human-authored options with bounded numeric knobs."""

    def __init__(self, skills: list[SkillProfile] | None = None):
        self.skills = {skill.skill_id: skill for skill in (skills or default_skills())}

    def get(self, skill_id: str) -> SkillProfile:
        try:
            return self.skills[skill_id]
        except KeyError as exc:
            raise ValueError(f"unknown skill: {skill_id}") from exc

    def record(self, skill_id: str, *, success: bool, collision: bool = False, reward: float = 0.0) -> None:
        self.get(skill_id).record(success, collision, reward)

    def evolve(self, skill_id: str, *, step: float = 0.1) -> dict[str, Any]:
        """Try one bounded mutation; keep it only when its empirical reward is better.

        This is deliberately conservative: after fewer than four executions it
        does not mutate. It is a parameter tuner, not automatic code synthesis.
        """
        skill = self.get(skill_id)
        if skill.executions < 4:
            return {"accepted": False, "reason": "insufficient_evidence", "version": skill.version}
        candidates = [key for key in sorted(skill.parameters)
                     if skill.min_parameters[key] < skill.max_parameters[key]]
        if not candidates:
            return {"accepted": False, "reason": "no_mutable_parameters", "version": skill.version}
        key = candidates[(skill.version - 1) % len(candidates)]
        old = skill.parameters[key]
        span = skill.max_parameters[key] - skill.min_parameters[key]
        direction = 1.0 if skill.success_rate >= 0.5 else -1.0
        proposed = min(skill.max_parameters[key], max(skill.min_parameters[key], old + direction * span * step))
        if proposed == old:
            return {"accepted": False, "reason": "parameter_at_bound", "version": skill.version}
        # A mutation is proposed as a new version; acceptance is deferred until
        # an independent evaluation window calls accept_mutation().
        return {"accepted": False, "pending": True, "parameter": key,
                "old_value": old, "proposed_value": proposed,
                "baseline_mean_reward": skill.total_reward / skill.executions,
                "version": skill.version + 1}

    def accept_mutation(self, skill_id: str, mutation: dict[str, Any], evaluation_reward: float) -> bool:
        skill = self.get(skill_id)
        baseline = float(mutation["baseline_mean_reward"])
        if float(evaluation_reward) <= baseline:
            return False
        key = str(mutation["parameter"])
        if key not in skill.parameters:
            raise ValueError("mutation parameter is not part of this skill")
        value = float(mutation["proposed_value"])
        if not skill.min_parameters[key] <= value <= skill.max_parameters[key]:
            raise ValueError("mutation is outside the skill's allowed bounds")
        skill.parameters[key] = value
        skill.version += 1
        return True

    def to_dict(self) -> dict[str, Any]:
        return {"schema_version": 1, "skills": [asdict(skill) for skill in self.skills.values()]}

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_suffix(output.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        temporary.replace(output)

    @classmethod
    def load(cls, path: str | Path) -> "SkillLibrary":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls([SkillProfile(**item) for item in payload.get("skills", [])])


def default_skills() -> list[SkillProfile]:
    """Explicit initial skill set; the adapter interprets these parameters."""
    return [
        SkillProfile(
            "initial_scan", "Take the initial RGB-D view and one bounded heading refresh.",
            # The runtime already receives front/left/right/down cameras. One
            # extra heading is enough to expose a complementary forward view;
            # three in-place turns waste the action budget before navigation.
            {"turn_degrees": 90.0, "max_views": 2},
            {"turn_degrees": 45.0, "max_views": 1},
            {"turn_degrees": 120.0, "max_views": 4},
            action_sequence=[{"op": "rotate", "repeat": "max_views - 1", "observe_after": True}],
        ),
        SkillProfile(
            "confirm_target", "Approach an observed target candidate and verify it from new views.",
            {"approach_standoff_m": 1.5, "confirmation_views": 2, "max_attempts": 6,
             "max_vertical_gap_m": 2.5, "vertical_probe_step_m": 0.25,
             "vertical_probe_moves": 8},
            {"approach_standoff_m": 1.0, "confirmation_views": 1, "max_attempts": 1,
             "max_vertical_gap_m": 1.0, "vertical_probe_step_m": 0.1,
             "vertical_probe_moves": 2},
            {"approach_standoff_m": 1.5, "confirmation_views": 5, "max_attempts": 6,
             "max_vertical_gap_m": 4.0, "vertical_probe_step_m": 0.5,
             "vertical_probe_moves": 16},
            action_sequence=[
                {"op": "navigate_to", "goal": "target_position", "standoff": "approach_standoff_m",
                 "max_moves": 8, "observe_after_each_action": True},
                {"op": "capture_views", "repeat": "confirmation_views", "turn_degrees": 45},
                {"op": "verify_target_evidence"},
            ],
        ),
        SkillProfile(
            "explore_region", "Visit a grounded map region, inspect new evidence, then replan.",
            {"max_region_visits": 2, "arrival_radius_m": 0.75},
            {"max_region_visits": 1, "arrival_radius_m": 0.25},
            {"max_region_visits": 5, "arrival_radius_m": 0.75},
            action_sequence=[{"op": "navigate_to", "goal": "region_waypoint",
                              "standoff": "arrival_radius_m", "max_moves": 8,
                              "observe_after_each_action": True},
                             {"op": "update_map_and_region_visit"}],
        ),
        SkillProfile(
            "search_vertical", "Inspect a new altitude from a depth-verified vertical corridor.",
            {"max_calls": 4}, {"max_calls": 1}, {"max_calls": 6},
            action_sequence=[{"op": "check_vertical_depth"}, {"op": "vertical_short_step"},
                             {"op": "reobserve_and_check_new_evidence"}],
        ),
        SkillProfile(
            "recover_progress", "Release a stalled navigation goal and verify progress after replanning.",
            {"max_attempts": 4}, {"max_attempts": 1}, {"max_attempts": 6},
            action_sequence=[{"op": "defer_stalled_goal"}, {"op": "replan_and_measure_progress"}],
        ),
        SkillProfile(
            "return_or_finish", "End the episode after executable exploration and recovery are exhausted.",
            {"return_when_no_candidate": 1.0},
            {"return_when_no_candidate": 0.0},
            {"return_when_no_candidate": 1.0},
            action_sequence=[{"op": "finish_episode"}],
        ),
        SkillProfile(
            "reobserve_scan", "Rotate once to refresh the map when grounded options are temporarily exhausted.",
            {"turn_degrees": 45.0, "max_views": 2},
            {"turn_degrees": 30.0, "max_views": 2},
            {"turn_degrees": 90.0, "max_views": 3},
            action_sequence=[{"op": "rotate", "repeat": "max_views - 1",
                              "observe_after": True}],
        ),
        SkillProfile(
            "inspect_global_graph",
            "Request the current global ConceptGraph before choosing a navigation skill.",
            {"include_edges": 1.0, "max_objects": 24.0},
            {"include_edges": 0.0, "max_objects": 1.0},
            {"include_edges": 1.0, "max_objects": 64.0},
            action_sequence=[{"op": "request_global_graph"},
                             {"op": "replan_after_tool_result"}],
        ),
    ]
