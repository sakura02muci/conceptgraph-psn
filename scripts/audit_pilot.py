#!/usr/bin/env python3
"""Summarize map, skill, and termination evidence from pilot episode traces."""

from __future__ import annotations

import argparse
import json
from collections import Counter
import math
from pathlib import Path
import statistics
from typing import Any


def _goal_points(value: Any) -> list[tuple[float, float, float]]:
    if not isinstance(value, (list, tuple)) or not value:
        return []
    values = value if isinstance(value[0], (list, tuple)) else [value]
    points = []
    for item in values:
        if not isinstance(item, (list, tuple)) or len(item) < 3:
            continue
        try:
            point = tuple(float(item[index]) for index in range(3))
        except (TypeError, ValueError):
            continue
        if all(math.isfinite(axis) for axis in point):
            points.append(point)
    return points


def _candidate_goal_distance(candidate: dict[str, Any], goal_points: list[tuple[float, float, float]]) -> float | None:
    centroid = candidate.get("centroid")
    if not goal_points or not isinstance(centroid, (list, tuple)) or len(centroid) < 3:
        return None
    try:
        point = tuple(float(centroid[index]) for index in range(3))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(axis) for axis in point):
        return None
    return min(math.dist(point, goal) for goal in goal_points)


def _grounding_audit(
    episodes: list[dict[str, Any]], goals: dict[str, list[tuple[float, float, float]]],
    success_radius_m: float = 3.0,
) -> dict[str, Any]:
    episode_rows = []
    all_candidates = []
    selected_candidates = []
    confirmed_outside = 0
    episodes_with_goal = 0
    episodes_with_near_candidate = 0
    for episode in episodes:
        task_id = episode["task_id"]
        goal_points = goals.get(task_id, [])
        if not goal_points:
            continue
        episodes_with_goal += 1
        latest_candidates: dict[str, dict[str, Any]] = {}
        for snapshot in episode.get("decision_map_audit", []):
            for candidate in snapshot.get("target_candidates", []):
                node_id = str(candidate.get("node_id", ""))
                if node_id:
                    latest_candidates[node_id] = candidate
        selected_by_id: dict[str, dict[str, Any]] = {}
        for outcome in episode.get("skill_outcomes", []):
            candidate = outcome.get("prior_candidate")
            if not isinstance(candidate, dict):
                continue
            node_id = str(candidate.get("node_id", ""))
            if not node_id:
                continue
            selected_by_id[node_id] = candidate
            distance = _candidate_goal_distance(candidate, goal_points)
            selected_candidates.append(distance)
            if outcome.get("success") and distance is not None and distance > success_radius_m:
                confirmed_outside += 1

        # Older traces do not contain decision snapshots; retain their selected
        # candidates so the same audit can be applied to historical pilots.
        candidate_source = latest_candidates or selected_by_id
        candidate_rows = []
        for node_id, candidate in candidate_source.items():
            distance = _candidate_goal_distance(candidate, goal_points)
            if distance is None:
                continue
            row = {"node_id": node_id, "label": candidate.get("label"),
                   "distance_to_goal_m": round(distance, 3),
                   "within_success_radius": distance <= success_radius_m,
                   "selected_for_confirmation": node_id in selected_by_id}
            candidate_rows.append(row)
            all_candidates.append(distance)
        has_near_candidate = any(item["within_success_radius"] for item in candidate_rows)
        episodes_with_near_candidate += int(has_near_candidate)
        episode_rows.append({
            "task_id": task_id,
            "candidate_count": len(candidate_rows),
            "selected_candidate_count": len(selected_by_id),
            "has_candidate_within_success_radius": has_near_candidate,
            "nearest_candidate_distance_m": (
                min(item["distance_to_goal_m"] for item in candidate_rows)
                if candidate_rows else None
            ),
            "candidates": candidate_rows,
        })
    return {
        "success_radius_m": success_radius_m,
        "episodes_with_ground_truth": episodes_with_goal,
        "episodes_with_candidate_within_success_radius": episodes_with_near_candidate,
        "episode_candidate_coverage": (
            episodes_with_near_candidate / episodes_with_goal if episodes_with_goal else None
        ),
        "unique_candidate_nodes": len(all_candidates),
        "candidate_nodes_within_success_radius": sum(d <= success_radius_m for d in all_candidates),
        "candidate_proximity_rate": (
            sum(d <= success_radius_m for d in all_candidates) / len(all_candidates)
            if all_candidates else None
        ),
        "selected_candidate_observations": len(selected_candidates),
        "selected_candidates_within_success_radius": sum(
            d is not None and d <= success_radius_m for d in selected_candidates
        ),
        "selected_candidate_proximity_rate": (
            sum(d is not None and d <= success_radius_m for d in selected_candidates)
            / len(selected_candidates) if selected_candidates else None
        ),
        "median_candidate_distance_to_goal_m": (
            round(statistics.median(all_candidates), 3) if all_candidates else None
        ),
        "confirmed_outside_success_radius": confirmed_outside,
        "episodes_detail": episode_rows,
    }


def audit(
    directory: Path, *, task_file: Path | None = None,
    success_radius_m: float = 3.0,
) -> dict[str, Any]:
    episodes = []
    for path in sorted(directory.glob("episode_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        feedback = result.get("simulator_feedback", {})
        evaluation = result.get("evaluation", {})
        decisions = result.get("decisions", [])
        outcomes = result.get("skill_outcomes", [])
        reasons = str(feedback.get("termination_reason") or "")
        if not reasons:
            if decisions and decisions[-1].get("skill") == "return_or_finish":
                reasons = "planner_finish"
            elif len(decisions) >= int(result.get("decision_budget", 12)) + 1:
                reasons = "decision_budget"
            else:
                reasons = "unknown"
        episodes.append({
            "task_id": str(result.get("task_id", path.stem[len("episode_"):])),
            "actions": int(result.get("action_count", 0)),
            "nodes": int(result.get("node_count", 0)),
            "target_candidates": int(result.get("target_candidate_count", 0)),
            "regions": int(result.get("region_count", 0)),
            "task_success": bool(evaluation.get("task_success", feedback.get("success"))),
            "collision": bool(evaluation.get("collision", feedback.get("collision"))),
            "termination_reason": reasons,
            "decisions": Counter(str(item.get("skill", "")) for item in decisions),
            "outcomes": Counter(
                (str(item.get("skill", "")), "collision" if item.get("collision")
                 else "success" if item.get("success") else "failure")
                for item in outcomes
            ),
            "fallback_decisions": sum("deterministic fallback" in str(item.get("reason", ""))
                                     for item in decisions),
            "decision_map_audit": result.get("decision_map_audit", []),
            "skill_outcomes": outcomes,
            "motion_checks": result.get("motion_checks", []),
            "action_trace": result.get("action_trace", []),
        })
    skill_counts = Counter()
    outcome_counts = Counter()
    fallback_reasons = Counter()
    for episode in episodes:
        skill_counts.update(episode["decisions"])
        outcome_counts.update(episode["outcomes"])
        for path in directory.glob(f"episode_{episode['task_id']}.json"):
            result = json.loads(path.read_text(encoding="utf-8"))
            for decision in result.get("decisions", []):
                diagnostic = decision.get("planner_diagnostics", {})
                if diagnostic.get("fallback"):
                    fallback_reasons[str(diagnostic.get("message") or diagnostic.get("exception_message") or "unknown")] += 1
        episode["decisions"] = dict(episode["decisions"])
        episode["outcomes"] = {f"{skill}:{status}": count
                                for (skill, status), count in episode["outcomes"].items()}
    goals: dict[str, list[tuple[float, float, float]]] = {}
    if task_file is not None:
        task_rows = json.loads(task_file.read_text(encoding="utf-8"))
        for task in task_rows:
            task_id = str(task.get("episode_id", task.get("task_id", "")))
            goal_pose = task.get("goal_pose", {})
            raw_goal = goal_pose.get("goal_position") if isinstance(goal_pose, dict) else None
            raw_goal = raw_goal or task.get("goal_position") or task.get("object_position")
            goals[task_id] = _goal_points(raw_goal)

    collision_actions = []
    for path in sorted(directory.glob("episode_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        checks = result.get("motion_checks", [])
        for action in result.get("action_trace", []):
            if not action.get("collision"):
                continue
            check = next((item for item in reversed(checks)
                          if item.get("collision_after_action")), {})
            collision_actions.append({
                "task_id": str(result.get("task_id", "")),
                "action": action.get("action"),
                "step_size_m": action.get("step_size"),
                "skill": check.get("skill"),
                "clearance_m": check.get("clearance_m"),
                "clearance_reserve_m": check.get("clearance_reserve_m"),
                "region_id": check.get("region_id"),
                "target_id": check.get("target_id"),
            })

    grounding = _grounding_audit(episodes, goals, success_radius_m) if goals else None
    return {
        "episodes": len(episodes),
        "termination_reasons": dict(Counter(e["termination_reason"] for e in episodes)),
        "task_successes": sum(e["task_success"] for e in episodes),
        "collisions": sum(e["collision"] for e in episodes),
        "fallback_decisions": sum(e["fallback_decisions"] for e in episodes),
        "fallback_validation_reasons": dict(fallback_reasons),
        "grounding_audit": grounding,
        "collision_action_audit": collision_actions,
        "decision_skill_counts": dict(skill_counts),
        "outcome_counts": {f"{skill}:{status}": count
                            for (skill, status), count in outcome_counts.items()},
        "episodes_detail": [
            {key: value for key, value in episode.items()
             if key not in {"decision_map_audit", "skill_outcomes", "motion_checks", "action_trace"}}
            for episode in episodes
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--task-file", type=Path,
                        help="task metadata with evaluator-only goal positions")
    parser.add_argument("--success-radius", type=float, default=3.0,
                        help="distance threshold used for candidate proximity")
    args = parser.parse_args()
    report = audit(args.directory, task_file=args.task_file,
                   success_radius_m=args.success_radius)
    output = args.output or args.directory / "audit.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
