"""DepthPerspective checks for a horizontal cylindrical vehicle envelope.

The envelope is a controller assumption, not a measured Unreal collision hull.
The default 0.45 m vertical half-height includes the vertical safety margin;
horizontal route/sweep radius and per-skill forward reserves remain separate.
"""
from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np

DEPTH_SATURATION_M = 65.0
DEFAULT_BODY_HALF_HEIGHT_M = 0.45


@lru_cache(maxsize=8)
def _camera_rays(height: int, width: int) -> tuple[np.ndarray, ...]:
    focal = width * 0.5  # All configured horizontal cameras have 90 degree FOV.
    ys, xs = np.mgrid[:height, :width].astype(np.float32)
    lateral = (xs - (width - 1) * .5) / focal
    vertical = (ys - (height - 1) * .5) / focal
    forward = 1.0 / np.sqrt(1.0 + lateral * lateral + vertical * vertical)
    return forward, lateral * forward, vertical * forward


def projected_horizontal_clearance(
    depth: Any, *, radius_m: float = .65,
    half_height_m: float = DEFAULT_BODY_HALF_HEIGHT_M,
    lookahead_m: float = 2.25,
    camera_forward_m: float = .55, camera_down_m: float = .08,
    minimum_valid_fraction: float = .50,
) -> dict[str, Any]:
    """Return root-axis clearance, rejecting unknown depth and thin hazards.

    Use every valid surface within the vehicle's vertical/lateral slab, so
    nearby ground below the envelope does not become a horizontal wall. Also
    require majority measured coverage of the projected cross-section ahead: absence
    of obstacle points (including saturated sky) alone never means free space.
    Front/Left/Right cameras share the same axial offset and intrinsics.
    """
    result: dict[str, Any] = {"clearance_m": None, "valid_fraction": 0.0,
                              "reason": "missing_depth", "obstacle_pixels": 0}
    if depth is None:
        return result
    values = np.asarray(depth, dtype=np.float32)
    if values.ndim == 3:
        values = values[..., 0]
    if values.ndim != 2 or not values.size:
        return result
    if radius_m <= 0 or half_height_m <= 0 or lookahead_m <= 0:
        raise ValueError("envelope dimensions and lookahead must be positive")
    height, width = values.shape
    focal = width * .5
    cx, cy = (width - 1) * .5, (height - 1) * .5
    reference = max(1.0, float(lookahead_m) - camera_forward_m)
    x0 = max(0, int(np.floor(cx - focal * radius_m / reference)))
    x1 = min(width, int(np.ceil(cx + focal * radius_m / reference)) + 1)
    y0 = max(0, int(np.floor(cy + focal * (-half_height_m - camera_down_m) / reference)))
    y1 = min(height, int(np.ceil(cy + focal * (half_height_m - camera_down_m) / reference)) + 1)
    valid = np.isfinite(values) & (values > .1) & (values < DEPTH_SATURATION_M)
    crop_valid = valid[y0:y1, x0:x1]
    coverage = float(crop_valid.mean()) if crop_valid.size else 0.0
    result["valid_fraction"] = coverage
    if crop_valid.sum() < 64 or coverage < minimum_valid_fraction:
        result["reason"] = "unknown_projected_corridor"
        return result
    ray_x, ray_y, ray_z = _camera_rays(height, width)
    axial = values * ray_x + camera_forward_m
    lateral = values * ray_y
    vertical = values * ray_z + camera_down_m
    blockers = (valid & (axial > 0.) & (np.abs(lateral) <= radius_m)
                & (np.abs(vertical) <= half_height_m))
    # A single measured thin obstacle must not disappear into a percentile.
    limit = float(axial[y0:y1, x0:x1][crop_valid].min())
    if blockers.any():
        limit = min(limit, float(axial[blockers].min()))
    result.update(clearance_m=limit, reason="measured_projected_corridor",
                  obstacle_pixels=int(blockers.sum()))
    return result
