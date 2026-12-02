"""Integrate local depth and propose connected routes and exploration frontiers."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
from .camera_rig import camera_offsets_body
from .motion import yaw_from_quaternion_xyzw


def _integrate_local_space(local_space: LocalFreeSpaceMap, current: Mapping[str, Any], layered_grid=None) -> None:
    """Fuse available front/side/down depth images into the local map."""
    raw = current.get("raw", {})
    depth_values = raw.get("depth") or []
    depth_images = []
    for value in depth_values:
        depth = np.asarray(value, dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        depth_images.append(depth if depth.ndim == 2 and depth.size else None)
    if not any(image is not None for image in depth_images):
        return
    state = raw.get("state", {}) if isinstance(raw, Mapping) else {}
    quaternion = state.get("orientation", state.get("quaternionr", []))
    try:
        yaw = yaw_from_quaternion_xyzw(quaternion)
        if layered_grid is not None:
            layered_grid.integrate(depth_images, current["pose"], yaw, camera_offsets_body(raw))
        local_space.integrate(
            depth_images, current["pose"], yaw,
            camera_offsets_body=camera_offsets_body(raw),
        )
    except (TypeError, ValueError, KeyError):
        # A malformed frame is already excluded from the ConceptGraph update;
        # keep the geometric layer conservative and simply wait for the next one.
        return


def _resolve_local_waypoint(
    local_space: LocalFreeSpaceMap,
    start: list[float],
    desired: list[float],
    *,
    max_snap_m: float = 2.5,
    max_path_m: float = 16.0,
    progressive: bool = False,
) -> dict[str, Any]:
    """Resolve a semantic waypoint to a connected observed-free pose.

    The local map only provides a conservative geometric suggestion.  The
    caller may keep the semantic waypoint when the map is still too sparse;
    the existing per-step depth gate remains the final motion check.
    """
    try:
        if progressive:
            resolved_path = local_space.advance_toward_path(
                start, desired, max_progress_m=min(4.0, max_path_m)
            )
        else:
            resolved_path = local_space.resolve_observation_path(
                start, desired, max_snap_m=max_snap_m, max_path_m=max_path_m
            )
    except (TypeError, ValueError, IndexError):
        resolved_path = None
    if resolved_path is None:
        return {
            "used": False,
            "reason": "no_connected_free_pose",
            "requested_waypoint": [float(value) for value in desired],
            "waypoint": [float(value) for value in desired],
            "path_length_m": None,
        }
    path, path_length = resolved_path
    # A* starts at a cell centre; the vehicle may be near its edge. Certify
    # the actual first segment with the same execution capsule before telling
    # the planner that this route is reachable.
    if path and hasattr(local_space, "forward_sweep_clear"):
        first = path[0]
        dx, dy = float(first[0]) - float(start[0]), float(first[1]) - float(start[1])
        if not local_space.forward_sweep_clear(
            start, math.atan2(dy, dx), math.hypot(dx, dy),
            clearance_m=local_space.body_radius_m,
        ):
            return {
                "used": False, "reason": "no_connected_free_pose",
                "requested_waypoint": [float(value) for value in desired],
                "waypoint": [float(value) for value in desired],
                "path_length_m": None,
            }
    point = path[-1]
    waypoint = [float(point[0]), float(point[1]), float(desired[2])]
    route = [[float(item[0]), float(item[1]), float(desired[2])] for item in path]
    return {
        "used": True,
        "reason": "connected_free_pose",
        "requested_waypoint": [float(value) for value in desired],
        "waypoint": waypoint,
        "path": route,
        "path_length_m": round(float(path_length), 3),
        "snap_distance_m": round(math.hypot(waypoint[0] - desired[0],
                                             waypoint[1] - desired[1]), 3),
    }


def _navigation_region_options(
    local_space: LocalFreeSpaceMap,
    pose: list[float] | tuple[float, ...],
    regions: list[dict[str, Any]],
    *,
    max_snap_m: float = 2.5,
    max_path_m: float = 16.0,
    frontier_limit: int = 2,
    visited_regions: Mapping[str, int] | None = None,
    blocked_regions: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Filter semantic regions by connected routes and add reachable frontiers.

    Semantic object anchors are not assumed traversable. ``advance_toward``
    supplies a nearby observed-free subgoal that makes geometric progress
    toward each anchor. Frontier candidates are observed-free cells adjacent
    to unknown cells and connected to the current pose in the local map.
    """
    start = [float(value) for value in pose[:3]]
    reachable: list[dict[str, Any]] = []
    visited_regions = visited_regions or {}
    blocked_regions = blocked_regions or {}
    semantic_regions = [
        region for region in regions
        if not region.get("blocked") and region.get("distance_eligible", True)
        and str(region.get("region_id", "")) not in blocked_regions
        and int(region.get("visit_count", 0)) < 2
    ]
    semantic_regions.sort(key=lambda region: (
        int(region.get("visit_count", 0)),
        -float(region.get("semantic_priority", 0)),
        float(region.get("distance_m", float("inf"))),
        -float(region.get("map_quality", 0.0)),
        str(region.get("region_id", "")),
    ))
    # Route checking is bounded: the LLM only needs a compact shortlist of
    # nearby semantic options, not an A* search for every graph region.
    for region in semantic_regions[:10]:
        desired = region.get("waypoint")
        if not isinstance(desired, (list, tuple)) or len(desired) < 3:
            continue
        plan = _resolve_local_waypoint(
            local_space, start, [float(value) for value in desired[:3]],
            max_snap_m=max_snap_m, max_path_m=max_path_m, progressive=True,
        )
        path = plan.get("path") or []
        if not plan.get("used") or not path:
            continue
        endpoint = [float(value) for value in path[-1][:3]]
        progress = math.hypot(endpoint[0] - start[0], endpoint[1] - start[1])
        if progress < max(0.25, local_space.resolution_m * 0.75):
            continue
        candidate = dict(region)
        if candidate.get("visit_count", 0) >= 2:
            continue
        candidate.update({
            "original_waypoint": [float(value) for value in desired[:3]],
            "waypoint": endpoint,
            "route_cost_m": float(plan.get("path_length_m") or progress),
            "semantic_anchor_reached": (
                math.hypot(endpoint[0] - float(desired[0]),
                           endpoint[1] - float(desired[1])) <= max_snap_m
            ),
            "navigation_kind": (
                "reachable_semantic_region"
                if math.hypot(endpoint[0] - float(desired[0]),
                              endpoint[1] - float(desired[1])) <= max_snap_m
                else "progressive_semantic_approach"
            ),
            "navigation_reachable": True,
            "semantic_goal_kind": region.get("navigation_kind"),
        })
        reachable.append(candidate)

    # Frontier search is based on observed geometry only. Keep a bounded set
    # of high-information cells so an LLM receives route-certified choices,
    # not every cell in the occupancy layer.
    start_cell = local_space.world_to_cell(start[:2])
    free_hits = getattr(local_space, "free_hits", {})
    occupied_hits = getattr(local_space, "occupied_hits", {})
    visited = getattr(local_space, "visited", set())
    frontier_cells: list[tuple[float, float, tuple[int, int], int]] = []
    neighbors = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)
                      if dx or dy)
    for cell in free_hits:
        if cell in visited or not local_space.is_traversable(cell):
            continue
        point = local_space.cell_to_world(cell, start[2])
        euclidean = math.hypot(float(point[0]) - start[0], float(point[1]) - start[1])
        if euclidean < max(0.75, local_space.resolution_m) or euclidean > max_path_m:
            continue
        unknown = sum(
            1 for dx, dy in neighbors
            if free_hits.get((cell[0] + dx, cell[1] + dy), 0) <= 0
            and not local_space._occupied((cell[0] + dx, cell[1] + dy))
        )
        if unknown < 2:
            continue
        # Favor unknown boundary length while mildly preferring nearby cells.
        score = float(unknown) / (euclidean + 0.5)
        frontier_cells.append((score, euclidean, cell, unknown))
    frontier_cells.sort(reverse=True)

    start_path = getattr(local_space, "_astar", None)
    added = 0
    selected_frontier_xy: list[tuple[float, float]] = []
    blocked_frontier_cells: list[tuple[int, int]] = []
    for blocked_id in blocked_regions:
        parts = str(blocked_id).split("_")
        if len(parts) == 3 and parts[0] == "frontier":
            try:
                blocked_frontier_cells.append((int(parts[1]), int(parts[2])))
            except ValueError:
                continue
    for _, _, cell, unknown in frontier_cells[: max(8, frontier_limit * 4)]:
        if added >= frontier_limit:
            break
        if any(math.hypot(cell[0] - bx, cell[1] - by) * local_space.resolution_m
               < max(.75, local_space.resolution_m * 1.5)
               for bx, by in blocked_frontier_cells):
            continue
        point = local_space.cell_to_world(cell, start[2])
        if any(math.hypot(float(point[0]) - x, float(point[1]) - y) < 2.5
               for x, y in selected_frontier_xy):
            continue
        try:
            path_cells = start_path(start_cell, cell) if callable(start_path) else None
        except (TypeError, ValueError, IndexError):
            path_cells = None
        if not path_cells or len(path_cells) < 2:
            continue
        route_cost = (len(path_cells) - 1) * float(local_space.resolution_m)
        if route_cost > max_path_m:
            continue
        x, y = int(cell[0]), int(cell[1])
        region_id = f"frontier_{x}_{y}"
        visits = int(visited_regions.get(region_id, 0))
        if visits >= 2 or region_id in blocked_regions:
            continue
        reachable.append({
            "region_id": region_id,
            "center": [round(float(point[0]), 2), round(float(point[1]), 2), start[2]],
            "waypoint": [float(point[0]), float(point[1]), start[2]],
            "distance_m": round(route_cost, 2),
            "distance_eligible": True,
            "node_ids": [],
            "labels": ["unknown_frontier"],
            "object_count": 0,
            "map_quality": round(unknown / len(neighbors), 3),
            "frontier_unknown_neighbors": int(unknown),
            "visit_count": visits,
            "failure_count": 0,
            "blocked": False,
            "block_reason": None,
            "explored_ratio": round(min(1.0, visits / 3.0), 3),
            "route_cost_m": round(route_cost, 3),
            "navigation_kind": "reachable_frontier",
            "navigation_reachable": True,
        })
        added += 1
        selected_frontier_xy.append((float(point[0]), float(point[1])))
    return reachable


def _safe_route_lookahead(local_space: LocalFreeSpaceMap, start: list[float],
                          route: list[list[float]], lookahead_m: float,
                          radius_m: float) -> list[float] | None:
    """Never shortcut a connected A* bend through an occupied capsule."""
    previous = start
    length = 0.0
    chosen = None
    for point in route:
        dx, dy = point[0] - start[0], point[1] - start[1]
        if not local_space.forward_sweep_clear(
            start, math.atan2(dy, dx), math.hypot(dx, dy), clearance_m=radius_m
        ):
            break
        length += math.hypot(point[0] - previous[0], point[1] - previous[1])
        chosen = list(point)
        previous = point
        if length >= lookahead_m:
            break
    return chosen
