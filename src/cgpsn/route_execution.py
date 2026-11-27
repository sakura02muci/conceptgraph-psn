"""Select an executable body-axis step along a certified local route."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import numpy as np

from .camera_rig import camera_offsets_body
from .depth_safety import projected_horizontal_clearance


def exploration_standoff(requested: float, region: Mapping[str, Any]) -> float:
    if region.get("semantic_anchor_reached") is False:
        return min(float(requested), .15)
    return float(requested)


def grounded_descent(raw: Mapping[str, Any], pose: Sequence[float],
                     candidate: Mapping[str, Any] | None, *, reserve_m: float,
                     radius_m: float, max_step_m: float = .25) -> dict[str, Any] | None:
    if not candidate or candidate.get("observations", 0) < 2 or candidate.get("confidence", 0.) < .25:
        return None
    if not math.isfinite(float(candidate.get("uncertainty_m", 0.))) or candidate.get("uncertainty_m", 0.) > .5:
        return None
    centroid = candidate.get("centroid")
    if not isinstance(centroid, (list, tuple)) or len(centroid) != 3:
        return None
    delta = float(centroid[2]) - float(pose[2])
    if not math.isfinite(delta) or delta <= 2.:
        return None
    images = raw.get("depth") or []
    if len(images) < 4 or not np.allclose(camera_offsets_body(raw)[3], 0., atol=1e-6):
        return None
    evidence = projected_horizontal_clearance(
        images[3], radius_m=radius_m, half_height_m=radius_m,
        camera_forward_m=0., camera_down_m=0.,
        minimum_valid_fraction=.95,
    )
    clearance = evidence["clearance_m"]
    if clearance is None:
        return None
    step = min(.25, max_step_m, delta - 2., float(clearance) - reserve_m)
    if step <= .10:
        return None
    return {"action": "descend", "step_m": step, "target_id": candidate["node_id"],
            "vertical_gap_m": delta, "clearance_m": float(clearance),
            "clearance_reserve_m": reserve_m, "down_depth_evidence": evidence}


def select_route_action(
    pose: Sequence[float], yaw: float, waypoint: Sequence[float],
    clearances: Mapping[str, float | None], local_space: Any, *,
    standoff_m: float, reserve_m: float, radius_m: float, max_step_m: float = 1.,
) -> dict[str, Any] | None:
    delta = (float(waypoint[0]) - float(pose[0]), float(waypoint[1]) - float(pose[1]))
    distance = math.hypot(*delta)
    if distance <= standoff_m + .10:
        return None
    candidates = []
    for action, offset in (("forward", 0.), ("left", -math.pi / 2), ("right", math.pi / 2)):
        clearance = clearances.get(action)
        if clearance is None or not math.isfinite(float(clearance)):
            continue
        heading = yaw + offset
        direction = (math.cos(heading), math.sin(heading))
        projection = delta[0] * direction[0] + delta[1] * direction[1]
        step = min(max_step_m, 1., projection, distance - standoff_m, float(clearance) - reserve_m)
        if step <= .10:
            continue
        remaining = math.hypot(delta[0] - direction[0] * step, delta[1] - direction[1] * step)
        progress = distance - remaining
        if progress < .05 or remaining < standoff_m:
            continue
        if not local_space.forward_sweep_clear(pose, heading, step, clearance_m=radius_m):
            continue
        candidates.append({"action": action, "step_m": step, "yaw_rad": heading,
                           "clearance_m": float(clearance), "progress_m": progress,
                           "clearance_reserve_m": reserve_m, "sweep_clear": True})
    return max(candidates, key=lambda candidate: (candidate["progress_m"], candidate["action"] == "forward")) if candidates else None
