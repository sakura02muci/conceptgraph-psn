"""Connect the persistent map, planner, and evolvable skill catalog."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
from typing import Any, Callable, Mapping

from .map_memory import GlobalMapMemory, MapView
from .planner import Planner
from .skills import SkillLibrary, outcome_reward


DEFAULT_UNREACHED_TARGET_RETRIES = 6


@dataclass
class Decision:
    skill: str
    target_id: str | None
    region_id: str | None
    target_position: list[float] | None
    region_waypoint: list[float] | None
    parameters: dict[str, float]
    reason: str
    map_step: int
    skill_version: int
    planner_diagnostics: dict[str, Any] = field(default_factory=dict)
    navigation_goal_key: str | None = None
    navigation_anchor: list[float] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ConceptGraphPSNAgent:
    """Choose grounded skill invocations; simulator execution is an adapter."""

    def __init__(self, memory: GlobalMapMemory, skills: SkillLibrary, planner: Planner):
        self.memory, self.skills, self.planner = memory, skills, planner

    def decide(
        self,
        graph: Mapping[str, Any],
        pose: list[float] | tuple[float, ...],
        task: str,
        *,
        observation: Mapping[str, Any] | None = None,
        target_filter: Callable[[list[dict[str, Any]], list[float] | tuple[float, ...]],
                                list[dict[str, Any]]] | None = None,
        region_filter: Callable[[list[dict[str, Any]], list[float] | tuple[float, ...]],
                                list[dict[str, Any]]] | None = None,
    ) -> tuple[Decision, MapView]:
        self._planner_called = False
        self._current_observation = observation
        view = self.memory.view(graph, pose, task)
        max_target_attempts = _bounded_attempts(
            self.skills.get("confirm_target").parameters.get(
                "max_attempts", DEFAULT_UNREACHED_TARGET_RETRIES
            )
        )
        for candidate in view.target_candidates:
            node_id = candidate["node_id"]
            if (candidate["confirmation_attempts"] >= max_target_attempts
                    or self.memory.target_navigation_failures.get(node_id, 0) >= max_target_attempts):
                self.memory.block_target(node_id, "candidate_attempt_budget_exhausted")
        view.target_candidates = [
            {**candidate, "confirmation_limit": max_target_attempts}
            for candidate in view.target_candidates
            if candidate["node_id"] not in self.memory.blocked_targets
            and not self.memory.navigation_deferred("target:" + candidate["node_id"], pose)
            and (candidate["node_id"] != view.confirmed_target_id
                 or candidate["node_id"] == self.memory.active_target_id)
        ]
        if target_filter is not None:
            view.target_candidates = target_filter(view.target_candidates, pose)
        if region_filter is not None:
            # Weak semantic evidence may justify observing from a closer free
            # pose without authorizing confirmation. Keep these routes subject
            # to the same geometry, visit and failure limits as exploration.
            for candidate in view.target_candidates:
                region_id = "approach_" + str(candidate["node_id"])
                view.regions.append({
                    "region_id": region_id,
                    "waypoint": [*candidate["centroid"][:2], float(pose[2])],
                    "center": list(candidate["centroid"]),
                    "node_ids": [candidate["node_id"]],
                    "labels": [candidate.get("label", "candidate")],
                    "distance_m": candidate["distance_m"],
                    "distance_eligible": True,
                    "map_quality": candidate["confidence"],
                    "visit_count": self.memory.visited_regions.get(region_id, 0),
                    "blocked": region_id in self.memory.blocked_regions,
                    "navigation_kind": "candidate_approach",
                    "semantic_priority": candidate.get("semantic_overlap", 0),
                })
            # Let the simulator adapter restrict semantic regions to local
            # routes that are connected in its observed free-space map and add
            # reachable frontier waypoints. Unit/planner-only callers retain
            # the original semantic-region behavior.
            view.regions = region_filter(view.regions, pose)
        view.regions = [region for region in view.regions
                        if not self.memory.navigation_deferred(
                            "target:" + str(region["region_id"])[len("approach_"):]
                            if str(region["region_id"]).startswith("approach_")
                            else "region:" + str(region["region_id"]), pose,
                            anchor=region.get("center") or region.get("original_waypoint") or region["waypoint"])]
        max_region_visits = _bounded_attempts(
            self.skills.get("explore_region").parameters.get("max_region_visits", 2)
        )
        target_selection_only = bool(getattr(self.planner, "target_selection_only", False))
        # Semantic confirmation is only visual evidence.  If the execution
        # layer has not reported geometric task success, keep approaching the
        # same node before spending the remaining budget on exploration.
        active_target = next(
            (candidate for candidate in view.target_candidates
             if candidate["node_id"] == self.memory.active_target_id
             and candidate.get("confirmation_ready", True)),
            None,
        ) if self.memory.active_target_id else None
        active_region = next(
            (region for region in view.regions
             if region.get("region_id") == self.memory.active_region_id
             and not region.get("blocked", False)
             and region.get("visit_count", 0) < max_region_visits),
            None,
        ) if self.memory.active_region_id else None
        # A newly observed object candidate is new evidence; let the planner
        # reconsider it instead of blindly continuing the committed route.
        candidate_ids = {item["node_id"] for item in view.target_candidates}
        if (self.memory.evidence_aware and active_target is not None
                and candidate_ids - getattr(self, "_candidate_ids", set())
                and int(view.motion_feedback.get("action_count", 0)) - getattr(self, "_last_evidence_replan", -8) >= 8):
            fresh = (observation or {}).get("candidate_evidence", {})
            if any(key in fresh and fresh[key].get("current_view", True)
                   for key in candidate_ids - getattr(self, "_candidate_ids", set())):
                active_target = None
                self.memory.clear_active_target()
                self._last_evidence_replan = int(view.motion_feedback.get("action_count", 0))
        if active_region is not None and candidate_ids - getattr(self, "_candidate_ids", set()):
            active_region = None
        self._candidate_ids = candidate_ids
        if active_region is None and self.memory.active_region_id:
            self.memory.clear_active_region()
        if target_selection_only and not view.scan_complete:
            # Scanning is an execution concern.  The target selector should
            # never spend an LLM call deciding whether the initial scan runs.
            choice = {
                "skill": "initial_scan", "target_id": None,
                "region_id": None, "reason": "perform the initial multi-view scan",
            }
        elif active_target is None and active_region is not None:
            choice = {
                "skill": "explore_region", "target_id": None,
                "region_id": active_region["region_id"],
                "reason": "continue the current reachable exploration goal until arrival or blockage",
            }
        elif active_target is not None:
            choice = {
                "skill": "confirm_target", "target_id": active_target["node_id"],
                "region_id": None,
                "reason": "continue the grounded target approach within its progress and attempt budgets",
            }
        else:
            self.memory.clear_active_target()
        # Reconsider alternatives after a commitment ends. Confirmation budgets
        # belong to individual candidates, never to the whole episode.
        planning_active = view.scan_complete or not target_selection_only
        if planning_active and active_target is None and active_region is None:
            if view.target_candidates:
                # Ask the configured planner to reconsider the available goals.
                choice = self._planner_choice(task, view, max_region_visits)
            elif target_selection_only:
                regions = [region for region in view.regions
                           if region.get("distance_eligible", True)
                           and not region.get("blocked", False)
                           and region.get("visit_count", 0) < max_region_visits]
                if regions:
                    # The simulator has already constrained these options to
                    # connected, executable regions; let the LLM rank them
                    # using the task and current visual evidence.
                    choice = self._planner_choice(task, view, max_region_visits)
                else:
                    choice = {
                        "skill": "reobserve_scan" if self.memory.reobserve_attempts < self.memory.max_reobservations
                        else "return_or_finish",
                        "target_id": None, "region_id": None,
                        "reason": "no grounded target or reachable region is currently available",
                    }
            else:
                choice = self._planner_choice(task, view, max_region_visits)
        # The scan budget applies only after executable map options are exhausted.
        if choice["skill"] in {"return_or_finish", "reobserve_scan"}:
            candidates = [candidate for candidate in view.target_candidates
                          if candidate["confirmation_attempts"] < max_target_attempts
                          and candidate.get("confirmation_ready", True)]
            if candidates:
                candidate = min(candidates, key=lambda item: (
                    -item["semantic_overlap"], item["distance_m"], -item["confidence"]
                ))
                choice = {"skill": "confirm_target", "target_id": candidate["node_id"],
                          "region_id": None,
                          "reason": "continue with another grounded target candidate"}
            else:
                regions = [region for region in view.regions
                           if region.get("distance_eligible", True)
                           and not region.get("blocked", False)
                           and region.get("visit_count", 0) < max_region_visits]
                if regions:
                    region = min(regions, key=lambda item: (
                        item.get("visit_count", 0), -float(item.get("semantic_priority", 0)),
                        item.get("distance_m", float("inf")),
                        item.get("region_id", ""),
                    ))
                    choice = {"skill": "explore_region", "target_id": None,
                              "region_id": region["region_id"],
                              "reason": "continue by exploring a mapped region"}
                elif self.memory.reobserve_attempts >= self.memory.max_reobservations:
                    choice = {"skill": "return_or_finish", "target_id": None,
                              "region_id": None, "reason": "bounded reobservation budget exhausted"}
                elif choice["skill"] == "return_or_finish":
                    choice = {"skill": "reobserve_scan", "target_id": None,
                              "region_id": None,
                              "reason": (
                                  "no executable grounded option remains; refresh the map "
                                  "from a bounded new heading before deciding to finish"
                              )}
        if choice["skill"] == "explore_region" and choice.get("region_id"):
            self.memory.active_region_id = str(choice["region_id"])
        elif choice["skill"] != "explore_region":
            self.memory.clear_active_region()
        skill = self.skills.get(choice["skill"])
        target = next((n for n in view.target_candidates if n["node_id"] == choice["target_id"]), None)
        region = next((r for r in view.regions if r["region_id"] == choice["region_id"]), None)
        decision = Decision(
            skill=skill.skill_id,
            target_id=target["node_id"] if target else None,
            region_id=region["region_id"] if region else None,
            target_position=target["centroid"] if target else None,
            region_waypoint=region["waypoint"] if region else None,
            parameters=dict(skill.parameters),
            reason=choice["reason"],
            map_step=view.map_step,
            skill_version=skill.version,
        )
        if target:
            decision.navigation_goal_key = "target:" + target["node_id"]
            decision.navigation_anchor = list(target["centroid"])
        elif region:
            rid = str(region["region_id"])
            decision.navigation_goal_key = (
                "target:" + rid[len("approach_"):] if rid.startswith("approach_")
                else "region:" + rid
            )
            decision.navigation_anchor = list(
                region.get("center") or region.get("original_waypoint") or region["waypoint"]
            )
        if isinstance(choice.get("parameters"), Mapping):
            for key, value in choice["parameters"].items():
                try:
                    decision.parameters[str(key)] = float(value)
                except (TypeError, ValueError):
                    continue
        diagnostic = (getattr(self.planner, "last_diagnostics", None)
                      if self._planner_called else
                      {"decision_source": "agent_control", "fallback": False})
        if diagnostic:
            decision.reason = decision.reason[:320]
            decision.planner_diagnostics = dict(diagnostic)
        return decision, view

    def _planner_choice(
        self, task: str, view: MapView, max_region_visits: int
    ) -> dict[str, Any]:
        """Keep exhausted regions visible in the audit but out of planning."""
        planning_view = replace(
            view,
            regions=[region for region in view.regions
                     if region.get("visit_count", 0) < max_region_visits],
        )
        self._planner_called = True
        planner = self.planner
        while hasattr(planner, "primary"):
            planner = planner.primary
        if hasattr(planner, "set_observation"):
            planner.set_observation(self._current_observation)
        return self.planner.choose(task, planning_view)

    def record_outcome(
        self,
        decision: Decision,
        *,
        success: bool,
        collision: bool = False,
        reward: float | None = None,
        task_success: bool | None = None,
        confirmation_attempted: bool = True,
        failure_reason: str | None = None,
        final_pose: list[float] | None = None,
    ) -> None:
        """Record only completed skill outcomes; caller supplies critic result."""
        if decision.skill == "initial_scan" and success:
            self.memory.mark_scan_complete()
        if decision.skill == "reobserve_scan":
            self.memory.record_reobservation(success and not collision)
        stalled = failure_reason in {"navigation_oscillation", "navigation_stalled",
                                     "navigation_recovery_exhausted", "navigation_goal_budget",
                                     "confirmation_viewpoint_unavailable", "navigation_noop",
                                     "execution_corridor_unavailable"}
        if stalled and decision.navigation_goal_key and final_pose is not None:
            self.memory.defer_navigation(decision.navigation_goal_key, final_pose, failure_reason,
                                         anchor=decision.navigation_anchor)
        if decision.skill == "explore_region" and decision.region_id and success:
            self.memory.mark_region_visited(decision.region_id)
            self.memory.clear_active_region()
        elif decision.skill == "explore_region" and decision.region_id and not stalled:
            self.memory.record_region_failure(
                decision.region_id, collision=collision, reason=failure_reason
            )
            if collision or failure_reason in {
                "swept_volume_blocked", "local_sweep_blocked", "no_progress",
                "no_route", "invalid_waypoint",
            }:
                self.memory.clear_active_region()
        if decision.skill == "confirm_target" and decision.target_id and not stalled:
            if confirmation_attempted:
                self.memory.record_target_confirmation(decision.target_id, confirmed=success)
            elif task_success is False and not collision and failure_reason == "partial_progress":
                self.memory.target_navigation_failures.pop(decision.target_id, None)
                self.memory.set_active_target(decision.target_id)
            elif task_success is False and not collision and failure_reason == "escape_progress":
                # Escape changes position but must not erase earlier failures.
                self.memory.set_active_target(decision.target_id)
            elif task_success is False and not collision:
                failures = self.memory.record_target_navigation_failure(decision.target_id)
                if failures >= _bounded_attempts(
                    decision.parameters.get("max_attempts", DEFAULT_UNREACHED_TARGET_RETRIES)
                ):
                    self.memory.block_target(
                        decision.target_id, "repeated_unreached_navigation"
                    )
                    self.memory.clear_active_target()
                else:
                    self.memory.set_active_target(decision.target_id)
            if task_success is False and not collision and confirmation_attempted:
                # A bounded approach can stop before the waypoint because the
                # local route needs another re-observed segment.  Preserve the
                # same grounded node across replans instead of treating the
                # first four-step partial approach as a rejected target.
                self.memory.set_active_target(decision.target_id)
            elif task_success:
                self.memory.clear_active_target()
        if reward is None:
            reward = outcome_reward(success, collision)
        self.skills.record(decision.skill, success=success, collision=collision, reward=reward)
        self.memory.record_skill_feedback(
            skill=decision.skill, reward=reward, success=success, collision=collision
        )

    def record_motion_feedback(
        self, *, action: str, progress_m: float, reward: float,
        collision: bool = False, displacement_m: float | None = None,
    ) -> None:
        """Feed observed action reward into the state seen by the next plan."""
        self.memory.record_motion_feedback(
            action=action, progress_m=progress_m, reward=reward, collision=collision,
            displacement_m=displacement_m,
        )


def _bounded_attempts(value: Any) -> int:
    try:
        return max(1, min(16, int(value)))
    except (TypeError, ValueError):
        return DEFAULT_UNREACHED_TARGET_RETRIES
