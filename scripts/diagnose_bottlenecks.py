#!/usr/bin/env python3
"""Audit whether pilot failures come from map recall, ranking, or execution.

The report is descriptive. Evaluator goal positions are used only to audit
logged candidates and are never passed to the policy.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any


def _distance(a: Any, b: Any) -> float | None:
    if not isinstance(a, (list, tuple)) or not isinstance(b, (list, tuple)):
        return None
    if len(a) < 3 or len(b) < 3:
        return None
    try:
        value = math.dist([float(x) for x in a[:3]], [float(x) for x in b[:3]])
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _task_goals(task_file: Path) -> dict[str, list[float]]:
    tasks = json.loads(task_file.read_text(encoding="utf-8"))
    goals: dict[str, list[float]] = {}
    for task in tasks:
        task_id = str(task.get("episode_id", task.get("task_id", "")))
        pose = task.get("goal_pose", {})
        goal = pose.get("goal_position") if isinstance(pose, dict) else None
        goal = goal or task.get("goal_position") or task.get("object_position")
        if isinstance(goal, (list, tuple)) and len(goal) >= 3:
            goals[task_id] = [float(value) for value in goal[:3]]
    return goals


def diagnose(directory: Path, task_file: Path, radius_m: float = 3.0) -> dict[str, Any]:
    goals = _task_goals(task_file)
    episodes = []
    all_candidate_distances: list[float] = []
    selected_candidate_distances: list[float] = []
    outcomes = Counter()
    blocks = Counter()
    fallback_count = 0
    zero_motion_finishes = 0
    for path in sorted(directory.glob("episode_*.json")):
        result = json.loads(path.read_text(encoding="utf-8"))
        task_id = str(result.get("task_id", path.stem.removeprefix("episode_")))
        goal = goals.get(task_id)
        candidates: dict[str, dict[str, Any]] = {}
        selected: set[str] = set()
        for snapshot in result.get("decision_map_audit", []):
            for item in snapshot.get("target_candidates", []):
                node_id = str(item.get("node_id", ""))
                if node_id:
                    candidates[node_id] = item
            target_id = snapshot.get("selected_target_id")
            if target_id:
                selected.add(str(target_id))
            for decision in [snapshot]:
                diagnostic = decision.get("planner_diagnostics", {})
                fallback_count += int(bool(diagnostic.get("fallback")))
        near_count = 0
        for node_id, item in candidates.items():
            distance = _distance(item.get("centroid"), goal)
            if distance is None:
                continue
            all_candidate_distances.append(distance)
            if distance <= radius_m:
                near_count += 1
            if node_id in selected:
                selected_candidate_distances.append(distance)
        for outcome in result.get("skill_outcomes", []):
            skill = str(outcome.get("skill", "unknown"))
            status = "collision" if outcome.get("collision") else "success" if outcome.get("success") else "failure"
            outcomes[f"{skill}:{status}"] += 1
        for check in result.get("motion_checks", []):
            reason = check.get("blocked_reason")
            if reason:
                blocks[str(reason)] += 1
        feedback = result.get("simulator_feedback", {})
        if feedback.get("termination_reason") == "planner_finish":
            trace = result.get("action_trace", [])
            if sum(float(item.get("step_size") or 0.0) for item in trace if item.get("action") == "forward") < 0.5:
                zero_motion_finishes += 1
        episodes.append({
            "task_id": task_id,
            "success": bool(result.get("evaluation", {}).get("task_success", feedback.get("success"))),
            "collision": bool(result.get("evaluation", {}).get("collision", feedback.get("collision"))),
            "candidate_count": len(candidates),
            "near_candidate_count": near_count,
            "selected_candidate_count": len(selected),
            "termination_reason": str(feedback.get("termination_reason") or result.get("agent_termination_reason", "")),
            "action_count": int(result.get("action_count", 0)),
        })
    near_episodes = sum(row["near_candidate_count"] > 0 for row in episodes)
    return {
        "directory": str(directory),
        "task_file": str(task_file),
        "episodes": len(episodes),
        "task_successes": sum(row["success"] for row in episodes),
        "collisions": sum(row["collision"] for row in episodes),
        "episodes_with_candidate_within_radius": near_episodes,
        "candidate_count": len(all_candidate_distances),
        "candidate_within_radius": sum(value <= radius_m for value in all_candidate_distances),
        "selected_candidate_count": len(selected_candidate_distances),
        "selected_candidate_within_radius": sum(value <= radius_m for value in selected_candidate_distances),
        "median_candidate_distance_m": (
            sorted(all_candidate_distances)[len(all_candidate_distances) // 2]
            if all_candidate_distances else None
        ),
        "fallback_decisions": fallback_count,
        "zero_motion_planner_finishes": zero_motion_finishes,
        "skill_outcomes": dict(outcomes),
        "motion_block_reasons": dict(blocks),
        "episodes_detail": episodes,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--radius", type=float, default=3.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = diagnose(args.directory, args.task_file, args.radius)
    output = args.output or args.directory / "bottleneck_diagnosis.json"
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
