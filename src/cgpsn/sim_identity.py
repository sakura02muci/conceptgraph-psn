"""Fail-closed scene identity queries for legacy short-name simulator APIs."""

import re

import numpy as np


def require_unique_object(world, name: str) -> str:
    if not isinstance(name, str) or not name:
        raise ValueError("An explicit object name is required")
    if "/" in name or ":" in name:
        raise ValueError("This simulator API has not been verified to accept full object paths")
    matches = world.list_objects("^" + re.escape(name) + "$")
    if not isinstance(matches, list) or matches != [name]:
        raise ValueError(f"Object lookup is missing or ambiguous: {name!r} ({matches!r})")
    return name


def checked_tag_pose(world, tag: str, expected_position, expected_quaternion, tolerance_m=.001):
    """Verify a preassigned unique tag against a known full-path transform."""
    if not isinstance(tag, str) or not re.fullmatch(r"CGPSN_[A-Za-z0-9_]+", tag):
        raise ValueError("Repair requires an explicit CGPSN unique tag")
    expected = np.asarray(expected_position, dtype=float)
    quaternion = np.asarray(expected_quaternion, dtype=float)
    if (expected.shape != (3,) or quaternion.shape != (4,)
            or not np.isfinite(expected).all() or not np.isfinite(quaternion).all()
            or not np.isfinite(tolerance_m) or tolerance_m <= 0
            or not np.isclose(np.linalg.norm(quaternion), 1., atol=1e-5)):
        raise ValueError("Expected identity transform must be finite with a unit quaternion")
    pose = world.get_object_pose(tag)
    actual = np.asarray([pose["translation"][axis] for axis in "xyz"], dtype=float)
    actual_quaternion = np.asarray([pose["rotation"][axis] for axis in "xyzw"], dtype=float)
    if (not np.isfinite(actual).all() or not np.isfinite(actual_quaternion).all()
            or np.linalg.norm(actual - expected) > tolerance_m
            or min(np.linalg.norm(actual_quaternion - quaternion),
                   np.linalg.norm(actual_quaternion + quaternion)) > 1e-5):
        raise ValueError(f"Unique tag {tag!r} did not resolve to the expected full-path transform")
    return pose
