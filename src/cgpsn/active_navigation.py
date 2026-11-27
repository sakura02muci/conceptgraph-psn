"""Success-first RGB-D motion proposals with explicit finite-horizon risk."""

from collections import Counter
from functools import lru_cache
import math

import numpy as np

from .camera_rig import horizontal_camera_parameters


@lru_cache(maxsize=8)
def _rays(height, width):
    rows, columns = np.mgrid[:height, :width].astype(np.float32)
    lateral = (columns - (width - 1) * .5) / (width * .5)
    vertical = (rows - (height - 1) * .5) / (width * .5)
    axial = 1. / np.sqrt(1. + lateral * lateral + vertical * vertical)
    return axial, lateral * axial, vertical * axial


def motion_evidence(raw, action, *, radius_m=.65, half_height_m=.45,
                    horizontal_reserve_m=.75, vertical_reserve_m=.60):
    indices = {"forward": 0, "left": 1, "right": 2, "descend": 3, "ascend": 4}
    if action not in indices:
        raise ValueError("Expected a measured translation direction")
    images = raw.get("depth") or []
    index = indices[action]
    result = {"action": action, "step_m": 0., "camera_index": index,
              "reason": "missing_directional_depth", "risk_mode": "reject"}
    if index >= len(images):
        return result
    values = np.asarray(images[index], dtype=np.float32)
    if values.ndim == 3:
        values = values[..., 0]
    if values.ndim != 2 or not values.size:
        return result
    axial_ray, lateral_ray, vertical_ray = _rays(*values.shape)
    usable = np.isfinite(values) & (values > .1)
    measured = usable & (values < 65.)
    axial = values * axial_ray
    lateral = values * lateral_ray
    vertical = values * vertical_ray
    is_vertical = action in ("ascend", "descend")
    if is_vertical:
        offset = float(raw.get("up_camera_offset_m", 0.)) if action == "ascend" else 0.
        axial = axial + offset
        footprint = lateral * lateral + vertical * vertical <= radius_m * radius_m
        blockers = measured & footprint & (axial > 0.)
        projected = (lateral_ray * lateral_ray + vertical_ray * vertical_ray) <= (radius_m / max(.5, 1.5 - offset)) ** 2
        reserve = vertical_reserve_m
        maximum_step = .5
    else:
        parameters = horizontal_camera_parameters(raw, index)
        axial = axial + parameters["camera_forward_m"]
        vertical = vertical + parameters["camera_down_m"]
        blockers = measured & (axial > 0.) & (np.abs(lateral) <= radius_m) & (np.abs(vertical) <= half_height_m)
        reference = 2.
        projected = ((np.abs(lateral_ray / axial_ray) <= radius_m / reference)
                     & (np.abs(vertical_ray / axial_ray + parameters["camera_down_m"] / reference) <= half_height_m / reference))
        reserve = horizontal_reserve_m
        maximum_step = 1.
    count = int(projected.sum())
    coverage = float(usable[projected].mean()) if count else 0.
    measured_fraction = float(measured[projected].mean()) if count else 0.
    saturated_fraction = float((usable & ~measured)[projected].mean()) if count else 0.
    nearest = float(axial[blockers].min()) if blockers.any() else None
    result.update(usable_fraction=coverage, measured_fraction=measured_fraction,
                  saturated_fraction=saturated_fraction, nearest_surface_m=nearest,
                  clearance_reserve_m=reserve, obstacle_pixels=int(blockers.sum()))
    if count < 16 or coverage < .20:
        result["reason"] = "insufficient_directional_depth"
        return result
    available = maximum_step if nearest is None else min(maximum_step, nearest - reserve)
    if coverage < .60:
        available = min(available, .25)
    if available < .10:
        result["reason"] = "measured_body_corridor_blocked"
        return result
    result.update(step_m=float(available), reason="fresh_body_corridor",
                  risk_mode="bounded_partial_coverage" if coverage < .60 else
                  "saturated_far_range" if saturated_fraction > .4 else "measured")
    return result


class ActiveExplorer:
    def __init__(self, start_pose, *, radius_m=.65, half_height_m=.45):
        self.start_pose = list(start_pose)
        self.radius_m = radius_m
        self.half_height_m = half_height_m
        self.visits = Counter()
        self.record(start_pose)

    @staticmethod
    def cell(pose):
        return tuple(int(math.floor(float(value) / 1.25)) for value in pose[:3])

    def record(self, pose):
        self.visits[self.cell(pose)] += 1

    def options(self, raw):
        return {action: motion_evidence(raw, action, radius_m=self.radius_m,
                                       half_height_m=self.half_height_m)
                for action in ("forward", "left", "right", "ascend", "descend")}

    def choose(self, raw, pose, yaw, goal, *, standoff_m=.25, allow_detour=True):
        evidence = self.options(raw)
        distance = math.dist(pose, goal)
        choices = []
        horizontal_gap = math.dist(pose[:2], goal[:2])
        vertical_gap = float(goal[2]) - float(pose[2])
        for action, measurement in evidence.items():
            step = measurement["step_m"]
            if step <= 0.:
                continue
            endpoint = list(pose)
            is_vertical = action in ("ascend", "descend")
            if is_vertical:
                sign = -1. if action == "ascend" else 1.
                aligned = sign * vertical_gap > .4
                horizontal_available = any(evidence[name]["step_m"] >= .25 for name in ("forward", "left", "right"))
                if not aligned and horizontal_available:
                    continue
                if aligned:
                    step = min(step, abs(vertical_gap) - .25)
                elif not allow_detour:
                    continue
                endpoint[2] += sign * step
                if abs(endpoint[2] - self.start_pose[2]) > 7.:
                    continue
            else:
                angle = yaw + {"forward": 0., "left": -math.pi / 2, "right": math.pi / 2}[action]
                step = min(step, max(.1, horizontal_gap - min(standoff_m, .9)))
                endpoint[0] += step * math.cos(angle)
                endpoint[1] += step * math.sin(angle)
            if step < .10:
                continue
            progress = distance - math.dist(endpoint, goal)
            visits = self.visits[self.cell(endpoint)]
            if not allow_detour and progress < .02:
                continue
            if progress < -.6 or (progress < .02 and visits >= 3):
                continue
            novelty = 1. / (1. + visits)
            score = 2. * progress + .30 * novelty - .18 * min(visits, 6)
            if is_vertical and abs(vertical_gap) > 1.5:
                score += .25
            choices.append({**measurement, "step_m": float(step), "endpoint": endpoint,
                            "progress_m": progress, "novelty": novelty, "score": score})
        return max(choices, key=lambda item: item["score"]) if choices else None

    def region_options(self, regions, pose, raw, yaw, *, visited_regions, blocked_regions):
        result = []
        for region in regions:
            region_id = str(region["region_id"])
            if (region.get("blocked") or region_id in blocked_regions
                    or not region.get("distance_eligible", True) or region.get("visit_count", 0) >= 2):
                continue
            candidate = dict(region)
            if region_id.startswith("approach_"):
                candidate["waypoint"] = list(region["center"])
            candidate.update(navigation_kind="depth_reactive_" + str(region.get("navigation_kind", "semantic_region")),
                             navigation_reachable=None, requires_fresh_motion_check=True)
            result.append(candidate)
        motion_options = self.options(raw)
        horizontal_available = any(motion_options[name]["step_m"] >= .25 for name in ("forward", "left", "right"))
        for action, evidence in motion_options.items():
            if evidence["step_m"] < .25:
                continue
            if action in ("ascend", "descend"):
                if horizontal_available:
                    continue
                endpoint = [float(pose[0]), float(pose[1]), float(pose[2]) + (-1.5 if action == "ascend" else 1.5)]
                if abs(endpoint[2] - self.start_pose[2]) > 7.:
                    continue
            else:
                angle = yaw + {"forward": 0., "left": -math.pi / 2, "right": math.pi / 2}[action]
                endpoint = [float(pose[0]) + 3. * math.cos(angle), float(pose[1]) + 3. * math.sin(angle), float(pose[2])]
            cell = self.cell(endpoint)
            region_id = "active_frontier_" + "_".join(str(value) for value in cell)
            visits = int(visited_regions.get(region_id, 0))
            if region_id in blocked_regions or visits >= 2 or self.visits[cell] >= 3:
                continue
            result.append({"region_id": region_id, "center": endpoint, "waypoint": endpoint,
                           "distance_m": math.dist(pose, endpoint), "distance_eligible": True, "node_ids": [],
                           "labels": ["depth_supported_exploration"], "object_count": 0,
                           "map_quality": evidence["usable_fraction"], "frontier_unknown_neighbors": max(0, 8 - self.visits[cell]),
                           "visit_count": visits, "failure_count": 0, "blocked": False,
                           "navigation_kind": "depth_reactive_frontier", "navigation_reachable": None,
                           "requires_fresh_motion_check": True, "semantic_priority": 0.})
        return result


def meets_collision_limit(collisions, completed, *, limit=.40, required=10):
    return completed == required and 0 <= collisions <= completed and collisions / completed <= limit
