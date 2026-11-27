#!/usr/bin/env python3
"""Compare a saved simulator impact with the preceding RGB-D camera geometry."""

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cgpsn.depth_safety import projected_horizontal_clearance
from cgpsn.camera_rig import camera_offsets_body, horizontal_camera_parameters
from conceptgraphs_uav.geometry import project_depth_to_world, quaternion_xyzw_to_rotation


def xyz(value):
    return np.asarray([value[k] for k in ("x", "y", "z")] if isinstance(value, dict) else value)


def depth_contact_evidence(depth, camera_impact, fov_degrees=90., patch_radii=(2, 5, 15, 32)):
    """Compare a contact with finite metric ray depths without inferring its cause."""
    depth = np.asarray(depth)
    point = np.asarray(camera_impact, dtype=float)
    if depth.ndim != 2 or not depth.size:
        raise ValueError("Depth must be a nonempty 2-D image")
    if point.shape != (3,) or not np.isfinite(point).all():
        raise ValueError("Contact must have three finite camera-frame coordinates")
    if not 0 < fov_degrees < 180:
        raise ValueError("Horizontal FOV must be between 0 and 180 degrees")
    expected = float(np.linalg.norm(point))
    result = {"expected_ray_distance_m": expected,
              "expected_axial_distance_m": float(point[0]),
              "ray_minus_axial_m": float(expected - point[0]),
              "expected_in_depth_valid_range": bool(.1 < expected < 65.),
              "status": "behind_camera", "patches": []}
    if point[0] <= 0:
        return result
    height, width = depth.shape
    focal = .5 * width / math.tan(math.radians(fov_degrees) * .5)
    pixel = [focal * point[1] / point[0] + (width - 1) / 2,
             focal * point[2] / point[0] + (height - 1) / 2]
    result["pixel"] = pixel
    result["status"] = "outside_image"
    if not (0 <= pixel[0] < width and 0 <= pixel[1] < height):
        return result
    result["status"] = "in_view"
    column, row = np.clip(np.rint(pixel), [0, 0], [width - 1, height - 1]).astype(int)
    measured = float(depth[row, column])
    valid_sample = bool(np.isfinite(measured) and .1 < measured < 65.)
    result.update(nearest_pixel=[int(column), int(row)],
                  measured_ray_distance_m=measured if valid_sample else None,
                  ray_residual_m=measured - expected if valid_sample else None)
    tolerance = max(.05, .02 * expected)
    result["diagnostic_match_tolerance_m"] = tolerance
    for radius in patch_radii:
        if radius < 0 or int(radius) != radius:
            raise ValueError("Patch radii must be nonnegative integers")
        radius = int(radius)
        patch = depth[max(0, row-radius):min(height, row+radius+1),
                      max(0, column-radius):min(width, column+radius+1)]
        values = patch[np.isfinite(patch) & (patch > .1) & (patch < 65.)]
        result["patches"].append({
            "radius_pixels": radius, "sample_count": int(patch.size),
            "valid_count": int(values.size),
            "minimum_ray_m": float(values.min()) if values.size else None,
            "median_ray_m": float(np.median(values)) if values.size else None,
            "matching_ray_count": int((np.abs(values - expected) <= tolerance).sum()),
        })
    return result


def saved_occupancy_evidence(metadata, impact, root, end):
    """Inspect saved endpoint evidence, not unrecorded free or unknown cells."""
    local = metadata.get("local_map")
    if local is None:
        return {"available": False}
    cells = local.get("occupied", [])
    result = {"available": True, "saved_cells": len(cells),
              "nearest_saved_cell_to_impact_m": None,
              "nearest_blocking_cell_to_impact_m": None,
              "blocking_cells_intersecting_actual_sweep": 0,
              "limitation": "Only saved occupied endpoints; cannot reconstruct all free/unknown cells or earlier frames."}
    if not cells:
        return result
    resolution = float(local["resolution_m"])
    points = np.asarray([(np.asarray(cell["cell"]) + .5) * resolution for cell in cells])
    distances = np.linalg.norm(points - np.asarray(impact)[:2], axis=1)
    result["nearest_saved_cell_to_impact_m"] = float(distances.min())
    blocking = np.asarray([bool(cell["blocks_sweep"]) for cell in cells])
    if blocking.any():
        result["nearest_blocking_cell_to_impact_m"] = float(distances[blocking].min())
        segment = np.asarray(end)[:2] - np.asarray(root)[:2]
        squared_length = float(segment @ segment)
        projection = (np.clip((points - np.asarray(root)[:2]) @ segment / squared_length, 0, 1)
                      if squared_length > 1e-9 else np.zeros(len(points)))
        nearest = np.asarray(root)[:2] + projection[:, None] * segment
        sweep_distances = np.linalg.norm(points - nearest, axis=1)
        radius = float(local["body_radius_m"]) + resolution * math.sqrt(.5)
        result["blocking_cells_intersecting_actual_sweep"] = int((blocking & (sweep_distances <= radius)).sum())
    return result


def analyze(directory: Path, radius_m: float = .65, half_height_m: float = .45) -> dict:
    metadata = json.loads((directory / "metadata.json").read_text())
    state, action = metadata["state_before"], metadata["action"]
    root = xyz(state["position"])
    body_rotation = quaternion_xyzw_to_rotation(np.asarray(state["orientation"]))
    impact = xyz(action["collision_info"]["impact_point"])
    end = xyz(action["pose_after"])
    segment = end[:2] - root[:2]
    squared_length = float(segment @ segment)
    cameras = []
    offsets = camera_offsets_body(metadata)
    blind_radius = min(float(offsets[0, 0]), float(-offsets[1, 1]), float(offsets[2, 1]))
    blind_radius = max(0., blind_radius)
    for index, angle in enumerate((0., -math.pi / 2, math.pi / 2)):
        depth = np.load(directory / f"camera_{index}_depth.npy")
        if depth.ndim == 3:
            depth = depth[..., 0]
        c, s = math.cos(angle), math.sin(angle)
        camera_rotation = np.asarray([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        offset = offsets[index]
        camera_impact = ((impact - root) @ body_rotation - offset) @ camera_rotation
        h, w = depth.shape
        record = {"camera_id": index, "impact_in_camera_m": camera_impact.tolist(),
                  "impact_in_view": False,
                  "depth_contact_evidence": depth_contact_evidence(depth, camera_impact),
                  "gate": projected_horizontal_clearance(depth, radius_m=radius_m,
                                                          half_height_m=half_height_m,
                                                          **horizontal_camera_parameters(metadata, index))}
        if camera_impact[0] > 0:
            uv = [.5 * w * camera_impact[1] / camera_impact[0] + (w - 1) / 2,
                  .5 * w * camera_impact[2] / camera_impact[0] + (h - 1) / 2]
            record["impact_pixel"] = uv
            record["impact_in_view"] = bool(0 <= uv[0] < w and 0 <= uv[1] < h)
            if record["impact_in_view"]:
                u, v = int(uv[0]), int(uv[1])
                record["measured_ray_distance_m"] = float(depth[v, u])
                record["impact_ray_distance_m"] = float(np.linalg.norm(camera_impact))
        points = project_depth_to_world(depth, np.zeros(3), np.array([0., 0., 0., 1.]),
                                        stride=1, max_depth=65.)
        points = (points @ camera_rotation.T + offset) @ body_rotation.T + root
        points = points[np.abs(points[:, 2] - root[2]) <= half_height_m]
        if len(points):
            projection = (np.clip((points[:, :2] - root[:2]) @ segment / squared_length, 0, 1)
                          if squared_length > 1e-9 else np.zeros(len(points)))
            closest = root[:2] + projection[:, None] * segment
            distances = np.linalg.norm(points[:, :2] - closest, axis=1)
            record["nearest_observed_surface_to_sweep_m"] = float(distances.min())
            record["observed_surface_points_inside_body_sweep"] = int((distances <= radius_m).sum())
        cameras.append(record)
    return {
        "collision": bool(action["collision"]), "actor": action["collision_info"].get("object_name"),
        "impact_distance_from_root_before_m": float(np.linalg.norm(impact - root)),
        "impact_in_any_current_horizontal_view": any(c["impact_in_view"] for c in cameras),
        "camera_assumptions": {"fov_degrees": 90., "offsets_body_m": offsets.tolist()},
        "body_assumptions": {"radius_m": radius_m, "half_height_m": half_height_m},
        "near_field_coverage": {
            "root_centered_horizontal_blind_disk_radius_m": blind_radius,
            "impact_inside_blind_disk_xy": bool(np.linalg.norm((impact-root)[:2]) < blind_radius),
            "scope": "Front/Left/Right outward-facing cameras only; independent of depth samples. Down camera excluded.",
            "depth_clearance_certifies_full_body": False,
        },
        "saved_occupancy_evidence": saved_occupancy_evidence(metadata, impact, root, end),
        "cameras": cameras,
        "interpretation": (
            "Current-frame visibility diagnostic only. A depth clearance is not a full-body "
            "collision certificate. Prior-view evidence and Unreal collision-mesh bounds "
            "must also be inspected; this does not measure the collision hull."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = analyze(args.snapshot)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
