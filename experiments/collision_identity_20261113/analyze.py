"""Verify exact UE component identities and exported simple convex collision faces."""

import json
import math
from pathlib import Path
import re

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
NUMBER = r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?"
VECTOR = re.compile(rf"\(X=({NUMBER}),Y=({NUMBER}),Z=({NUMBER})\)")


def parse_dumps(text):
    headers = list(re.finditer(r"\*\*\* Property dump for object '([^']+)' \*\*\*", text))
    dumps = {}
    for index, header in enumerate(headers):
        end = headers[index+1].start() if index+1 < len(headers) else len(text)
        properties = dict(re.findall(r"\]  (\w+)=(.*)", text[header.end():end]))
        dumps[header[1]] = {"line": text.count("\n", 0, header.start())+1, "properties": properties}
    return dumps


def vector(value):
    match = VECTOR.fullmatch(value)
    if match is None:
        raise ValueError("Expected one complete UE vector")
    result = np.asarray([float(component) for component in match.groups()])
    if not np.isfinite(result).all():
        raise ValueError("Vector coordinates must be finite")
    return result


def component_transform(properties):
    if properties.get("AttachParent") != "None":
        raise ValueError("Attached component requires its parent world transform")
    angles = {name: float(value) for name, value in re.findall(rf"(Pitch|Yaw|Roll)=({NUMBER})", properties["RelativeRotation"])}
    if set(angles) != {"Pitch", "Yaw", "Roll"} or abs(angles["Pitch"]) > 1e-8 or abs(angles["Roll"]) > 1e-8:
        raise ValueError("This diagnostic supports only the measured yaw-only components")
    yaw = math.radians(angles["Yaw"])
    rotation = np.array([[math.cos(yaw), -math.sin(yaw), 0.],
                         [math.sin(yaw), math.cos(yaw), 0.], [0., 0., 1.]])
    scale = vector(properties["RelativeScale3D"])
    if not np.isfinite(scale).all() or (scale <= 0).any():
        raise ValueError("Scale must be finite and positive")
    return vector(properties["RelativeLocation"]), rotation, scale


def convex_elements(geometry):
    if "Transform=" in geometry:
        raise ValueError("Non-default per-element transform needs independent handling")
    pattern = r"VertexData=\((.*?)\),IndexData=\((.*?)\),ElemBox="
    elements = []
    for vertex_text, index_text in re.findall(pattern, geometry):
        vertices = np.asarray([[float(component) for component in match]
                               for match in VECTOR.findall(vertex_text)], dtype=float)
        indices = np.asarray([int(value) for value in index_text.split(",")], dtype=int)
        if len(vertices) < 4 or len(indices) % 3 or (indices < 0).any() or (indices >= len(vertices)).any():
            raise ValueError("Malformed exported convex vertices or triangle indices")
        elements.append((vertices, indices.reshape(-1, 3)))
    if geometry.count("VertexData=") != len(elements):
        raise ValueError("Some exported convex elements could not be parsed")
    return elements


def convex_planes(vertices, triangles):
    vertices = np.asarray(vertices, dtype=float)
    faces = vertices[np.asarray(triangles, dtype=int)]
    normals = np.cross(faces[:, 1]-faces[:, 0], faces[:, 2]-faces[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    valid = lengths > 1e-10
    normals = normals[valid] / lengths[valid, None]
    anchors = faces[valid, 0]
    centroid = vertices.mean(axis=0)
    flip = np.einsum("ij,ij->i", normals, centroid-anchors) > 0
    normals[flip] *= -1
    constants = -np.einsum("ij,ij->i", normals, anchors)
    if len(normals) < 4 or (vertices @ normals.T + constants).max() > 1e-5:
        raise ValueError("Exported triangle faces do not bound the supplied convex volume")
    return normals, constants


def ray_interval(origin, direction, normals, constants):
    origin = np.asarray(origin, dtype=float)
    direction = np.asarray(direction, dtype=float)
    length = np.linalg.norm(direction)
    if not np.isfinite(origin).all() or not np.isfinite(direction).all() or length <= 1e-12:
        raise ValueError("Ray needs a finite origin and a finite nonzero direction")
    direction = direction / length
    values = normals @ origin + constants
    slopes = normals @ direction
    parallel = np.abs(slopes) < 1e-10
    if (values[parallel] > 1e-7).any():
        return None
    lower, upper = 0., float("inf")
    for value, slope in zip(values[~parallel], slopes[~parallel]):
        distance = -value / slope
        if slope < 0:
            lower = max(lower, distance)
        else:
            upper = min(upper, distance)
    if upper < lower:
        return None
    return [float(lower), float(upper)]


def analyze_contact(task_id, level, actor, asset, dumps):
    component_path = f"/Game/FantasyCityStreet/Levels/{level}.{level}:PersistentLevel.{actor}.StaticMeshComponent0"
    component = dumps["StaticMeshComponent " + component_path]
    properties = component["properties"]
    asset_path = f"/Game/FantasyCityStreet/Meshes/{asset}.{asset}"
    mesh = dumps["StaticMesh " + asset_path]
    body_name = next(name for name in dumps if name.startswith("BodySetup " + asset_path + ":"))
    body = dumps[body_name]
    translation, rotation, scale = component_transform(properties)
    snapshot = ROOT / f"experiments/collision_sync_fix_20261112_232259/navigation/_collision/episode_{task_id}"
    metadata = json.loads((snapshot / "metadata.json").read_text())
    collision = metadata["action"]["collision_info"]
    contact_ned = np.asarray(collision["impact_point"], dtype=float)
    contact_ue = contact_ned * [100., 100., -100.]
    normal_ue = np.asarray(collision["normal"], dtype=float) * [1., 1., -1.]
    records = json.loads((ROOT / f"experiments/depth_collision_calibration_20261113/task_{task_id}/pre_cameras/camera_records.json").read_text())
    elements = []
    for element_index, (local_vertices, triangles) in enumerate(convex_elements(body["properties"]["AggGeom"])):
        world_vertices = (local_vertices * scale) @ rotation.T + translation
        normals, constants = convex_planes(world_vertices, triangles)
        distances = normals @ contact_ue + constants
        closest = int(np.argmin(np.abs(distances)))
        views = []
        for camera in records:
            image = camera["metadata"]["2"]
            origin = np.asarray([image[f"pos_{axis}"] for axis in "xyz"]) * [100., 100., -100.]
            interval = ray_interval(origin, contact_ue-origin, normals, constants)
            measured = camera.get("depth_at_nearest_pixel_m")
            valid_measured = measured is not None and .1 < measured < 65.
            views.append({"camera": camera["camera"], "contact_in_view": camera["impact_in_view"],
                          "collision_volume_ray_interval_m": [value/100 for value in interval] if interval else None,
                          "expected_contact_ray_m": camera["impact_ray_m"],
                          "measured_depth_m": measured if valid_measured else None})
        elements.append({"element_index": element_index, "vertex_count": len(local_vertices),
                         "triangle_count": len(triangles), "vertices_local_cm": local_vertices.tolist(),
                         "triangles": triangles.tolist(), "vertices_world_ned_m": (world_vertices * [.01, .01, -.01]).tolist(),
                         "maximum_halfspace_distance_m": float(distances.max()/100),
                         "nearest_face_distance_m": float(abs(distances[closest])/100),
                         "face_normal_dot_collision_normal": float(normals[closest] @ (normal_ue/np.linalg.norm(normal_ue))),
                         "contact_within_0_1mm_of_hull": bool(distances.max() <= .01 and abs(distances[closest]) <= .01),
                         "camera_rays": views})
    bounds = mesh["properties"]["ExtendedBounds"]
    center_match = re.search(r"Origin=(\(.*?\)),BoxExtent=(\(.*?\)),", bounds)
    center = ((vector(center_match[1]) * scale) @ rotation.T + translation) * [.01, .01, -.01]
    local_contact = (contact_ue-translation) @ rotation / scale
    bounds_excess = np.abs(local_contact-vector(center_match[1])) - vector(center_match[2])
    return {"task_id": task_id, "component_path": component_path, "mesh_path": asset_path,
            "body_setup": body_name, "source_lines": {"component": component["line"], "mesh": mesh["line"], "body": body["line"]},
            "collision_trace_flag": body["properties"].get("CollisionTraceFlag"),
            "collision_profile": re.search(r'CollisionProfileName="([^"]+)"', properties["BodyInstance"])[1],
            "component_translation_ue_cm": translation.tolist(), "component_scale": scale.tolist(),
            "convex_element_count": len(elements), "elements": elements,
            "render_bounds_center_ned_m": center.tolist(),
            "render_bounds_obb_size_m": (vector(center_match[2])*scale*.02).tolist(),
            "contact_inside_render_bounds_with_1cm_tolerance": bool((bounds_excess <= 1.).all()),
            "contact_local_cm": local_contact.tolist()}


def main():
    log = OUT / "hull_dump/server_logs/N_Island_0_37840.log"
    dumps = parse_dumps(log.read_text(errors="replace"))
    (OUT / "exported_object_properties.json").write_text(json.dumps(dumps, indent=2) + "\n")
    tasks = [analyze_contact("24", "L_Showcase", "StaticMeshActor_77", "SM_Temple", dumps),
             analyze_contact("5", "L_Props", "StaticMeshActor_321", "SM_Stall_01", dumps)]
    summary = {"source_log": str(log), "default_shape_complexity": dumps["PhysicsSettings /Script/Engine.Default__PhysicsSettings"]["properties"]["DefaultShapeComplexity"], "tasks": tasks}
    (OUT / "analysis.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
    for task in tasks:
        print(task["task_id"], task["component_path"], "convex", task["convex_element_count"],
              "nearest face m", task["elements"][0]["nearest_face_distance_m"],
              "normal alignment", task["elements"][0]["face_normal_dot_collision_normal"])


if __name__ == "__main__":
    main()
