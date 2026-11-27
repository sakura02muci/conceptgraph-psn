"""Select measured first steps and observation headings for local exploration."""

from __future__ import annotations

import math

from .active_navigation import motion_evidence
from .motion import turn_toward, yaw_from_quaternion_xyzw
from .motion_safety import HORIZONTAL_OFFSETS, assess_horizontal_action
from .progress import distance_xy
from .sim_clearance import (_assess_fresh_horizontal_probe, _directional_clearance,
                            _front_clearance_profile_m, _side_clearance_profile_m)


def _bootstrap_scan_turns(local_space, position, radius_m, *, multiview_detection, parameters):
    evidence = local_space.assess_forward_sweep(position, 0., 0., radius_m)
    if evidence["status"] == "unknown":
        return [45.] * 8
    if multiview_detection:
        return []
    return [float(parameters.get("turn_degrees", 90.))] if int(parameters.get("max_views", 2)) > 1 else []


def _bootstrap_exit_direction(local_space, position, raw, radius_m, half_height_m, reserve_m,
                              *, allow_unknown_probe):
    """End observation when there is a measured first step; planning still chooses the route."""
    state = raw.get("state", {})
    yaw = yaw_from_quaternion_xyzw(state.get("orientation", state.get("quaternionr", [])))
    checks = _first_steps(local_space, position, yaw, raw, radius_m, half_height_m,
                          reserve_m, allow_unknown_probe)
    return next((check["action"] for check in checks if check["step_m"] >= .25), None)


def _first_steps(local_space, pose, yaw, raw, radius, half_height, reserve, allow_unknown, *, max_step_m=.25):
    """Certify only the next body-axis translation from this exact observation."""
    dims = dict(radius_m=radius, half_height_m=half_height)
    front = _front_clearance_profile_m(raw, **dims)
    clearances = {"forward": _directional_clearance(front), **_side_clearance_profile_m(raw, **dims)}
    checks = []
    for action, clearance in clearances.items():
        check = dict(action=action, clearance_m=clearance, step_m=0., reason="depth_unknown")
        checks.append(check)
        if clearance is None or not math.isfinite(clearance):
            continue
        if max_step_m >= .5:
            fresh = motion_evidence(raw, action, **dims, horizontal_reserve_m=reserve)
            long_step = min(max_step_m, clearance - reserve, fresh["step_m"])
            for candidate in dict.fromkeys((long_step, .5)):
                if not .5 <= candidate <= long_step:
                    continue
                evidence = assess_horizontal_action(local_space, pose, yaw, action, candidate, radius)
                if evidence["status"] == "clear":
                    check.update(step_m=candidate, heading=yaw + HORIZONTAL_OFFSETS[action],
                                 reason="local_sweep_clear")
                    break
            if check["step_m"]:
                continue
        step = min(.25, clearance - reserve)
        if step <= .10:
            check["reason"] = "insufficient_clearance"
            continue
        evidence = assess_horizontal_action(local_space, pose, yaw, action, step, radius)
        check["reason"] = "local_sweep_" + evidence["status"]
        if evidence["status"] == "unknown" and allow_unknown:
            fresh = motion_evidence(raw, action, **dims)
            gate = _assess_fresh_horizontal_probe(local_space, pose, yaw, action, step, radius, fresh["step_m"])
            if gate["allowed"]:
                step = gate["step_m"]
                check["reason"] = "fresh_depth_probe"
            else:
                check["reason"] = gate["blocked_reason"]
                continue
        elif evidence["status"] != "clear":
            continue
        if step > .10:
            check.update(step_m=step, heading=yaw + HORIZONTAL_OFFSETS[action])
    return checks


def _step_towards(checks, pose, goal, standoff, cap=.25):
    dx, dy = goal[0] - pose[0], goal[1] - pose[1]
    distance = math.hypot(dx, dy)
    choices = []
    for check in checks:
        step = min(check["step_m"], distance - standoff, cap)
        if step <= .10:
            continue
        angle = check["heading"]
        alignment = (dx * math.cos(angle) + dy * math.sin(angle)) / distance
        if alignment < .5 or math.hypot(dx-step*math.cos(angle), dy-step*math.sin(angle)) >= distance:
            continue
        choices.append((alignment, step, check))
    if choices:
        _, step, check = max(choices, key=lambda x: x[:2])
        return {**check, "step_m": step}
    return None


def _first_step_regions(regions, pose, checks, local_space, visits, blocked, *, max_step_m=.25):
    """Offer semantic leads and explicit body directions under the same first-step test."""
    options = []
    for region in regions:
        rid, waypoint = region["region_id"], region.get("waypoint")
        if (not waypoint or region.get("blocked") or not region.get("distance_eligible", True)
                or rid in blocked or visits.get(rid, 0) >= 2):
            continue
        step = _step_towards(checks, pose, waypoint, 0., max_step_m) if distance_xy(pose, waypoint) > .15 else None
        if step:
            options.append({**region, "first_step_direction": step["action"],
                            "first_step_m": step["step_m"]})
    options = sorted(options, key=lambda r: (-r.get("semantic_priority", 0), r.get("distance_m", 0)))[:9]
    for check in checks:
        if not check["step_m"]:
            continue
        h = check["heading"]
        end = [pose[0]+math.cos(h), pose[1]+math.sin(h), pose[2]]
        x, y = local_space.world_to_cell(end[:2])
        rid = f"direction_{x}_{y}"
        if rid in blocked or visits.get(rid, 0) >= 2 or any(r["region_id"] == rid for r in options):
            continue
        options.append(dict(region_id=rid, waypoint=end, center=end, distance_m=1.,
                            labels=[check["action"]], node_ids=[], map_quality=0., blocked=False,
                            visit_count=visits.get(rid, 0), distance_eligible=True,
                            navigation_kind="local_direction", first_step_direction=check["action"],
                            first_step_m=check["step_m"]))
    return options


def _current_target_crop(observation, target_id):
    # Raw only: evidence retained by the planner from earlier frames does not qualify.
    entry = observation.get("current_crops", {}).get(target_id, {})
    return entry if entry.get("image") else None


def _confirmation_look(observation, target_id, pose, yaw, center):
    if _current_target_crop(observation, target_id):
        return None
    return turn_toward(yaw, center[0] - pose[0], center[1] - pose[1])
