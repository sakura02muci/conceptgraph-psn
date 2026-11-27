"""Small, testable geometry helpers for bounded waypoint skills."""

from __future__ import annotations

import math
from typing import Iterable


def yaw_from_quaternion_xyzw(quaternion: Iterable[float]) -> float:
    values = [float(value) for value in quaternion]
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        raise ValueError("orientation must be four finite xyzw values")
    x, y, z, w = values
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if norm <= 1e-12:
        raise ValueError("orientation quaternion must be non-zero")
    x, y, z, w = (value / norm for value in values)
    return math.atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))


def turn_toward(current_yaw: float, dx: float, dy: float) -> tuple[str, float] | None:
    """Return one shortest signed-yaw action; AerialDojo left decreases yaw."""
    if not all(math.isfinite(value) for value in (current_yaw, dx, dy)):
        raise ValueError("yaw and waypoint delta must be finite")
    if math.hypot(dx, dy) <= 1e-8:
        return None
    desired = math.atan2(dy, dx)
    delta = (desired - current_yaw + math.pi) % (2.0 * math.pi) - math.pi
    if abs(delta) <= math.radians(2.0):
        return None
    # ProjectAirSim's rotl subtracts yaw; rotr adds it.
    action = "rotr" if delta > 0 else "rotl"
    return action, min(90.0, abs(math.degrees(delta)))


def bounded_translation(distance_m: float, standoff_m: float, step_m: float) -> float:
    """One forward step toward a waypoint, capped by budget and standoff."""
    if not all(math.isfinite(value) for value in (distance_m, standoff_m, step_m)):
        raise ValueError("distances must be finite")
    if distance_m < 0 or standoff_m < 0 or step_m <= 0:
        raise ValueError("distance/standoff must be non-negative and step positive")
    return min(step_m, max(0.0, distance_m - standoff_m))
