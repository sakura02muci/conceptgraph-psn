#!/usr/bin/env python3
"""Analyze a fixed-initial-heading, straight-flight counterfactual.

This is a geometry diagnostic. It does not run the detector or simulator and
never passes evaluator goal coordinates to the policy.  The visual count is an
ideal pinhole-camera upper bound; occlusion and GroundingDINO recall can only
reduce it.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping


DEFAULT_TASK_FILE = Path(
    "/DATA/DATANAS1/AerialDojo/SemanticOGS/ID_TESTS/1_BaseTasks/N_Island_0_B_Test/Task.json"
)
DEFAULT_MANIFEST = Path(__file__).resolve().parents[1] / "benchmarks/nisland0_basetask_50_manifest.json"


def yaw_from_quaternion_xyzw(quaternion: list[float] | tuple[float, ...]) -> float:
    if len(quaternion) < 4:
        raise ValueError("quaternion must have four values")
    x, y, z, w = (float(value) for value in quaternion[:4])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _point(value: Any) -> tuple[float, float, float]:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        raise ValueError("expected a three-dimensional point")
    point = tuple(float(value[index]) for index in range(3))
    if not all(math.isfinite(axis) for axis in point):
        raise ValueError("point contains a non-finite value")
    return point


def analyze_task(task: Mapping[str, Any], *, success_radius_m: float = 3.0,
                 fov_degrees: float = 90.0, max_forward_distance_m: float = 30.0,
                 camera_offset_forward_m: float = 0.55,
                 camera_offset_lateral_m: float = 0.0,
                 camera_offset_down_m: float = 0.08) -> dict[str, Any]:
    start_pose = task.get("start_pose") or {}
    goal_pose = task.get("goal_pose") or {}
    start = _point(start_pose.get("start_position") or task.get("start_position"))
    quaternion = start_pose.get("start_quaternion_xyzw") or start_pose.get("start_quaternionr")
    if quaternion is None:
        quaternion = task.get("start_quaternion_xyzw") or task.get("start_quaternionr")
    if not isinstance(quaternion, (list, tuple)):
        raise ValueError("task is missing start quaternion")
    goal = _point(goal_pose.get("goal_position") or task.get("goal_position") or task.get("object_position"))
    yaw = yaw_from_quaternion_xyzw(quaternion)
    dx, dy, dz = (goal[index] - start[index] for index in range(3))
    forward = (math.cos(yaw), math.sin(yaw))
    along = dx * forward[0] + dy * forward[1]
    lateral = -dx * forward[1] + dy * forward[0]
    horizontal_distance = math.hypot(dx, dy)
    camera_along = along - float(camera_offset_forward_m)
    camera_lateral = lateral - float(camera_offset_lateral_m)
    camera_vertical = dz - float(camera_offset_down_m)
    closest_ray_distance = math.sqrt(
        max(0.0, lateral * lateral + dz * dz) + min(along, 0.0) ** 2
    )
    perpendicular_distance = math.hypot(lateral, dz)
    max_forward = float(max_forward_distance_m)
    enters_success = False
    success_entry_distance = None
    if perpendicular_distance <= success_radius_m:
        half_chord = math.sqrt(max(0.0, success_radius_m ** 2 - perpendicular_distance ** 2))
        interval_start = along - half_chord
        interval_end = along + half_chord
        entry = max(0.0, interval_start)
        enters_success = interval_end >= 0.0 and interval_start <= max_forward
        if enters_success:
            success_entry_distance = entry

    half_fov = float(fov_degrees) / 2.0
    azimuth = (math.degrees(math.atan2(abs(camera_lateral), camera_along))
               if camera_along > 0 else 180.0)
    elevation = (math.degrees(math.atan2(abs(camera_vertical),
                                        math.hypot(camera_along, camera_lateral)))
                 if camera_along > 0 else 180.0)
    # In straight motion along the initial heading, target bearing only moves
    # farther from the camera center. It is therefore in the ideal frustum
    # during the trajectory iff its center is already inside the initial view.
    ideal_visual_upper_bound = bool(
        along > 0.0 and azimuth <= half_fov and elevation <= half_fov
    )
    return {
        "task_id": str(task.get("episode_id", task.get("task_id", ""))),
        "category": str(task.get("category") or task.get("goal_true_name") or ""),
        "start_position": [round(value, 6) for value in start],
        "goal_position": [round(value, 6) for value in goal],
        "initial_yaw_deg": round(math.degrees(yaw), 3),
        "forward_projection_m": round(along, 6),
        "lateral_offset_m": round(lateral, 6),
        "vertical_offset_m": round(dz, 6),
        "start_goal_distance_m": round(math.sqrt(dx * dx + dy * dy + dz * dz), 6),
        "horizontal_distance_m": round(horizontal_distance, 6),
        "closest_distance_to_fixed_forward_ray_m": round(closest_ray_distance, 6),
        "enters_success_radius": enters_success,
        "success_entry_distance_m": None if success_entry_distance is None else round(success_entry_distance, 6),
        "initial_azimuth_deg": round(azimuth, 3),
        "initial_elevation_deg": round(elevation, 3),
        "camera_offset_body_m": [float(camera_offset_forward_m),
                                 float(camera_offset_lateral_m),
                                 float(camera_offset_down_m)],
        "ideal_visual_upper_bound": ideal_visual_upper_bound,
        "fov_degrees": float(fov_degrees),
        "max_forward_distance_m": max_forward,
    }


def build_report(task_file: Path, manifest: Path | None = None, *, success_radius_m: float = 3.0,
                 fov_degrees: float = 90.0, max_forward_distance_m: float = 30.0,
                 camera_offset_forward_m: float = 0.55,
                 camera_offset_lateral_m: float = 0.0,
                 camera_offset_down_m: float = 0.08) -> dict[str, Any]:
    tasks = json.loads(task_file.read_text(encoding="utf-8"))
    if not isinstance(tasks, list):
        raise ValueError("task file must contain a list")
    by_id = {str(item.get("episode_id", item.get("task_id", ""))): item for item in tasks}
    if manifest is None:
        task_ids = list(by_id)
        selection = "all_tasks"
    else:
        manifest_data = json.loads(manifest.read_text(encoding="utf-8"))
        task_ids = [str(value) for value in manifest_data.get("task_ids", [])]
        selection = str(manifest_data.get("name", manifest))
    missing = [task_id for task_id in task_ids if task_id not in by_id]
    if missing:
        raise ValueError(f"manifest task IDs missing from task file: {missing}")
    rows = [analyze_task(by_id[task_id], success_radius_m=success_radius_m,
                         fov_degrees=fov_degrees, max_forward_distance_m=max_forward_distance_m,
                         camera_offset_forward_m=camera_offset_forward_m,
                         camera_offset_lateral_m=camera_offset_lateral_m,
                         camera_offset_down_m=camera_offset_down_m)
            for task_id in task_ids]
    def count(key: str) -> int:
        return sum(bool(row[key]) for row in rows)
    report = {
        "task_file": str(task_file),
        "manifest": str(manifest) if manifest else None,
        "selection": selection,
        "episode_count": len(rows),
        "success_radius_m": float(success_radius_m),
        "fov_degrees": float(fov_degrees),
        "max_forward_distance_m": float(max_forward_distance_m),
        "camera_offset_body_m": [float(camera_offset_forward_m),
                                 float(camera_offset_lateral_m),
                                 float(camera_offset_down_m)],
        "counts": {
            "enters_success_radius": count("enters_success_radius"),
            "ideal_visual_upper_bound": count("ideal_visual_upper_bound"),
            "positive_forward_projection": sum(row["forward_projection_m"] > 0.0 for row in rows),
            "within_success_radius_rate": count("enters_success_radius") / len(rows) if rows else None,
            "ideal_visual_upper_bound_rate": count("ideal_visual_upper_bound") / len(rows) if rows else None,
        },
        "by_category": {},
        "episode_details": rows,
        "interpretation": [
            "enters_success_radius is a geometric success upper bound for a fixed horizontal ray.",
            "ideal_visual_upper_bound means the goal center starts inside an unobstructed 90-degree front-camera frustum; it assumes perfect detection and no range limit.",
            "Neither count models obstacle collisions, occlusion, detector recall, or target extent.",
        ],
    }
    categories: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        categories.setdefault(row["category"], []).append(row)
    report["by_category"] = {
        category: {
            "episodes": len(category_rows),
            "enters_success_radius": sum(bool(row["enters_success_radius"]) for row in category_rows),
            "ideal_visual_upper_bound": sum(bool(row["ideal_visual_upper_bound"]) for row in category_rows),
        }
        for category, category_rows in sorted(categories.items())
    }
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", type=Path, default=DEFAULT_TASK_FILE)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--success-radius", type=float, default=3.0)
    parser.add_argument("--fov-degrees", type=float, default=90.0)
    parser.add_argument("--max-forward-distance", type=float, default=30.0)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.success_radius <= 0 or args.fov_degrees <= 0 or args.max_forward_distance <= 0:
        parser.error("radius, FOV, and max-forward-distance must be positive")
    report = build_report(
        args.task_file, args.manifest, success_radius_m=args.success_radius,
        fov_degrees=args.fov_degrees, max_forward_distance_m=args.max_forward_distance,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
