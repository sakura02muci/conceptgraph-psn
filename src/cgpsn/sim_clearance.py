"""Measure directional clearances and bound displacements for the simulator executor."""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np
from .camera_rig import horizontal_camera_parameters
from .depth_safety import projected_horizontal_clearance
from .motion_safety import assess_horizontal_action


def _depth_image(raw: Mapping[str, Any]) -> np.ndarray | None:
    depth_values = raw.get("depth") or []
    if not depth_values:
        return None
    depth = np.asarray(depth_values[0], dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    if depth.ndim != 2 or depth.size == 0:
        return None
    return depth


def _band_clearance_m(depth: np.ndarray, y0: float, y1: float,
                      x0: float, x1: float, *, percentile: float = 2.0,
                      minimum_valid: int = 64) -> float | None:
    height, width = depth.shape
    band = depth[int(height * y0):int(height * y1),
                 int(width * x0):int(width * x1)]
    valid = band[np.isfinite(band) & (band > 0.05) & (band < 65.0)]
    if valid.size < minimum_valid:
        return None
    return float(np.percentile(valid, percentile))


def _front_clearance_profile_m(raw: Mapping[str, Any], *, radius_m: float = .65,
                               half_height_m: float = .45) -> dict[str, float | None]:
    """Return projected root-axis clearance, using the complete body width."""
    depth = _depth_image(raw)
    if depth is None:
        return {"left": None, "center": None, "right": None}
    clearance = projected_horizontal_clearance(
        depth, radius_m=radius_m, half_height_m=half_height_m,
        **horizontal_camera_parameters(raw, 0),
    )["clearance_m"]
    # Preserve the diagnostic schema; all sectors now carry the full-envelope
    # limit. Wide image-sector percentiles are not motion clearances.
    return dict.fromkeys(("left", "center", "right"), clearance)


def _front_clearance_m(raw: Mapping[str, Any]) -> float | None:
    """Conservative projected-body depth clearance; None means unknown."""
    profile = _front_clearance_profile_m(raw)
    values = [value for value in profile.values() if value is not None]
    if len(values) < 3:
        return None
    return min(values)


def _side_clearance_profile_m(raw: Mapping[str, Any], *, radius_m: float = .65,
                              half_height_m: float = .45) -> dict[str, float | None]:
    """Return conservative lateral clearances from Left/Right cameras."""
    depth_values = raw.get("depth") or []
    result: dict[str, float | None] = {"left": None, "right": None}
    for index, name in ((1, "left"), (2, "right")):
        if index >= len(depth_values):
            continue
        depth = np.asarray(depth_values[index], dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        if depth.ndim == 2 and depth.size:
            result[name] = projected_horizontal_clearance(
                depth, radius_m=radius_m, half_height_m=half_height_m,
                **horizontal_camera_parameters(raw, index),
            )["clearance_m"]
    return result


def _lateral_escape_choice(
    yaw: float,
    waypoint_delta: tuple[float, float] | list[float],
    side_clearance: Mapping[str, float | None],
    *,
    requested_step_m: float,
    reserve_m: float,
    allow_detour: bool = False,
) -> dict[str, Any] | None:
    """Choose a depth-clear lateral step that makes progress toward a waypoint.

    Side-camera clearances are only candidate directions; the caller must still
    validate the swept vehicle volume before executing the returned action.
    """
    dx, dy = float(waypoint_delta[0]), float(waypoint_delta[1])
    norm = math.hypot(dx, dy)
    if norm <= 1e-8:
        return None
    desired = (dx / norm, dy / norm)
    options = []
    # Match the body-frame lateral actions and sweep headings used by the
    # existing blocked-sweep recovery path.
    for action, side_yaw in (("left", yaw - math.pi / 2.0),
                             ("right", yaw + math.pi / 2.0)):
        clearance = side_clearance.get(action)
        if clearance is None or not math.isfinite(float(clearance)):
            continue
        alignment = math.cos(side_yaw) * desired[0] + math.sin(side_yaw) * desired[1]
        if alignment < (-0.1 if allow_detour else 0.05):
            continue
        step = _clearance_limited_step(
            float(clearance), min(1.0, max(0.0, float(requested_step_m))),
            reserve_m=reserve_m, max_step_m=1.0,
        )
        if step <= 0.0:
            continue
        options.append((step * alignment, float(clearance), action, side_yaw, step, alignment))
    if not options:
        return None
    _, clearance, action, side_yaw, step, alignment = max(options)
    return {
        "action": action,
        "side_yaw_rad": side_yaw,
        "clearance_m": clearance,
        "step_m": step,
        "waypoint_alignment": alignment,
    }


def _angled_heading_candidates(
    yaw: float,
    waypoint_delta: tuple[float, float] | list[float],
    *,
    offsets_deg: tuple[float, ...] = (25.0, -25.0, 40.0, -40.0),
) -> list[dict[str, float]]:
    """Return bounded headings around a grounded waypoint bearing.

    These are observation headings, not permission to move. The caller must
    rotate, obtain fresh depth, apply the normal clearance gate, and validate
    the complete swept vehicle volume before advancing.
    """
    dx, dy = float(waypoint_delta[0]), float(waypoint_delta[1])
    if math.hypot(dx, dy) <= 1e-8:
        return []
    desired_yaw = math.atan2(dy, dx)
    candidates = []
    for offset_deg in offsets_deg:
        offset = math.radians(float(offset_deg))
        if not math.isfinite(offset) or abs(offset) > math.radians(60.0):
            continue
        candidate_yaw = desired_yaw + offset
        alignment = math.cos(offset)
        # Positive mathematical yaw is a rotr action in this simulator.
        delta = (candidate_yaw - float(yaw) + math.pi) % (2.0 * math.pi) - math.pi
        if abs(math.degrees(delta)) > 90.0:
            continue
        candidates.append({
            "yaw_rad": candidate_yaw,
            "turn_action_sign": 1.0 if delta >= 0.0 else -1.0,
            "turn_degrees": abs(math.degrees(delta)),
            "waypoint_alignment": alignment,
            "offset_degrees": float(offset_deg),
        })
    return candidates


def _directional_clearance(profile: Mapping[str, float | None]) -> float | None:
    """Require all three horizontal sectors before authorizing route motion."""
    values = [profile.get(name) for name in ("left", "center", "right")]
    if any(value is None or not math.isfinite(float(value)) for value in values):
        return None
    return min(float(value) for value in values)


def _vertical_clearance_m(raw: Mapping[str, Any]) -> float | None:
    """Require valid upper, middle, and lower depth bands for vertical motion."""
    profile = _vertical_clearance_profile_m(raw)
    values = [profile[name] for name in ("up", "center", "down")]
    if any(value is None for value in values):
        return None
    return min(values)


def _vertical_clearance_profile_m(raw: Mapping[str, Any]) -> dict[str, float | None]:
    """Return directional clearances for short vertical recovery moves."""
    depth = _depth_image(raw)
    if depth is None:
        return {"up": None, "center": None, "down": None}
    return {
        "up": _band_clearance_m(depth, 0.05, 0.35, 0.10, 0.90),
        "center": _band_clearance_m(depth, 0.30, 0.70, 0.10, 0.90),
        "down": _band_clearance_m(depth, 0.65, 0.95, 0.10, 0.90),
    }


def _vertical_escape_choice(
    raw: Mapping[str, Any], *, max_step_m: float = 0.25, reserve_m: float = 0.50
) -> dict[str, Any] | None:
    """Choose one short vertical move when the horizontal corridor is blocked."""
    profile = _vertical_clearance_profile_m(raw)
    options = [
        (float(value), name, "ascend" if name == "up" else "descend")
        for name, value in profile.items()
        if name != "center" and value is not None and math.isfinite(float(value))
    ]
    if not options:
        return None
    clearance, direction, action = max(options)
    step = _clearance_limited_step(
        clearance, max_step_m, reserve_m=reserve_m, max_step_m=max_step_m
    )
    if step <= 0.0:
        return None
    return {
        "action": action,
        "direction": direction,
        "clearance_m": clearance,
        "requested_step_m": max_step_m,
        "executed_step_m": step,
        "clearance_profile_m": profile,
        "clearance_reserve_m": reserve_m,
    }


def _clearance_limited_step(clearance_m: float | None, requested_step_m: float,
                            *, reserve_m: float = 0.75,
                            max_step_m: float = 0.5,
                            minimum_step_m: float = 0.10) -> float:
    """Use short, re-observed advances when depth clearance is limited."""
    if clearance_m is None or not math.isfinite(float(clearance_m)):
        return 0.0
    available = float(clearance_m) - reserve_m
    if available < minimum_step_m:
        return 0.0
    return min(float(requested_step_m), max_step_m, available)


def _bounded_vertical_moves(default_moves: int, override: int | None) -> int:
    """Apply the CLI vertical-probe override to every vertical reposition path."""
    bounded_default = max(0, min(16, int(default_moves)))
    if override is None:
        return bounded_default
    return max(0, min(16, int(override)))


def _reobserved_motion_cap(requested_step_m: float, *,
                           local_corridor: bool,
                           multiview_observation: bool) -> float:
    """Keep a one-meter bound while depth and sweep checks stay active.

    The caller already applies the directional depth gate and independent
    swept-volume check, so a second 0.20 m throttle only burns the action
    budget on replanning.
    """
    del local_corridor, multiview_observation
    return min(max(0.0, float(requested_step_m)), 1.0)


def _bounded_unknown_probe_step(requested_step_m: float, depth_step_m: float,
                                max_probe_m: float = 0.25) -> float:
    """Bound map-unknown motion by both a short probe and fresh directional depth."""
    values = (requested_step_m, depth_step_m, max_probe_m)
    if not all(math.isfinite(float(value)) for value in values):
        return 0.0
    if requested_step_m <= 0 or depth_step_m <= 0 or max_probe_m <= 0:
        return 0.0
    return min(float(requested_step_m), float(depth_step_m), float(max_probe_m))


def _assess_fresh_horizontal_probe(local_space, position, yaw: float, action: str,
                                   requested_step_m: float, clearance_m: float,
                                   depth_step_m: float) -> dict[str, Any]:
    """Keep occupied map evidence hard while allowing depth-checked unknown probes."""
    evidence = assess_horizontal_action(
        local_space, position, yaw, action, requested_step_m, clearance_m,
    )
    if evidence is None:
        return {"allowed": True, "step_m": requested_step_m, "evidence": None,
                "blocked_reason": None}
    if evidence["status"] == "blocked":
        return {"allowed": False, "step_m": 0.0, "evidence": evidence,
                "blocked_reason": "local_sweep_blocked"}
    if evidence["status"] == "clear":
        if depth_step_m + 1e-5 < requested_step_m:
            return {"allowed": False, "step_m": 0.0, "evidence": evidence,
                    "blocked_reason": "fresh_body_depth_gate"}
        return {"allowed": True, "step_m": requested_step_m, "evidence": evidence,
                "blocked_reason": None}
    probe_step = _bounded_unknown_probe_step(requested_step_m, depth_step_m)
    if probe_step <= 0:
        return {"allowed": False, "step_m": 0.0, "evidence": evidence,
                "blocked_reason": "fresh_body_depth_gate"}
    evidence = assess_horizontal_action(local_space, position, yaw, action,
                                        probe_step, clearance_m)
    if evidence is not None and evidence["status"] == "blocked":
        return {"allowed": False, "step_m": 0.0, "evidence": evidence,
                "blocked_reason": "local_sweep_blocked"}
    if evidence is not None and evidence["status"] == "unknown":
        evidence["fresh_depth_policy"] = "unknown_map_short_probe_with_fresh_depth"
        evidence["map_override"] = True
    return {"allowed": True, "step_m": probe_step, "evidence": evidence,
            "blocked_reason": None}


def _sweep_guard_enabled(frames_integrated: int) -> bool:
    """Use occupied-volume evidence whenever any camera frame was integrated."""
    return int(frames_integrated) > 0
