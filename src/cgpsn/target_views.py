"""Choose distinct observed-free confirmation views without evaluator coordinates."""

import math

import numpy as np


def segment_outside_target(start, end, center, radius_m):
    start_xy = np.asarray(start[:2], dtype=float)
    delta = np.asarray(end[:2], dtype=float) - start_xy
    relative = np.asarray(center[:2], dtype=float) - start_xy
    squared_length = float(delta @ delta)
    fraction = float(np.clip(relative @ delta / squared_length, 0., 1.)) if squared_length else 0.
    distance = float(np.linalg.norm(relative - fraction * delta))
    return math.isfinite(distance) and distance >= float(radius_m) - 1e-6


def select_confirmation_viewpoint(local_space, position, center, standoff_m, previous_views):
    if not previous_views:
        return None
    center = np.asarray(center, dtype=float)
    position = np.asarray(position, dtype=float)
    if (center.shape != (3,) or position.shape != (3,) or not np.isfinite([center, position]).all()
            or not math.isfinite(float(standoff_m)) or float(standoff_m) <= 0.):
        return None
    radius = max(float(standoff_m) + .5, float(np.linalg.norm(position[:2] - center[:2])))
    bearing = math.atan2(position[1] - center[1], position[0] - center[0])
    options = []
    for offset in (45., -45., 90., -90., 135., -135., 180.):
        angle = bearing + math.radians(offset)
        desired = [center[0] + radius * math.cos(angle),
                   center[1] + radius * math.sin(angle), position[2]]
        resolved = local_space.resolve_observation_path(position, desired, max_snap_m=.5, max_path_m=12.)
        if resolved is None:
            continue
        path, cost = resolved
        if not path:
            continue
        endpoint = np.asarray(path[-1], dtype=float)
        if any(np.linalg.norm(endpoint[:2] - np.asarray(view[:2])) < .75 for view in previous_views):
            continue
        endpoint_bearing = math.atan2(endpoint[1] - center[1], endpoint[0] - center[0])
        differences = [abs(math.atan2(math.sin(endpoint_bearing - math.atan2(view[1] - center[1], view[0] - center[0])),
                                      math.cos(endpoint_bearing - math.atan2(view[1] - center[1], view[0] - center[0]))))
                       for view in previous_views]
        if min(differences) < math.radians(20.):
            continue
        points = [position, *path]
        if not all(segment_outside_target(start, end, center, standoff_m)
                   for start, end in zip(points, points[1:])):
            continue
        options.append((float(cost), abs(offset), endpoint.tolist()))
    if not options:
        return None
    cost, _, waypoint = min(options)
    return {"waypoint": waypoint, "path_length_m": cost, "target_center": center.tolist(),
            "target_standoff_m": float(standoff_m), "reason": "distinct_connected_observation_pose"}


def confirmation_turns(view_count):
    count = max(0, min(5, int(view_count)))
    return [-45. if index % 2 == 0 else 45. for index in range(count)]
