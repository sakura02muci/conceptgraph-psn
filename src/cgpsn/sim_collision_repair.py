"""Verify native physics refreshes and guard disposable mesh replacements.

The caller must set and verify BodySetup complexity before calling this helper.
It does not modify cooked assets and is not a general scene repair facility.
"""

import re

import numpy as np

from cgpsn.sim_identity import checked_tag_pose, require_unique_object


def parse_material_overrides(component_dump):
    slots = {int(index): value.strip() for index, value in
             re.findall(r"\]  OverrideMaterials\((\d+)\)=(.*)", component_dump)}
    if not slots:
        return []
    if max(slots) >= 256 or set(slots) != set(range(max(slots) + 1)):
        raise ValueError("Material override slots must be contiguous and bounded")
    return [None if slots[index] == "None" else slots[index] for index in range(len(slots))]


def static_mesh_refresh_commands(specifications, body_setups):
    if not specifications:
        raise ValueError("At least one pinned static component is required")
    commands = []
    actors = set()
    meshes = set()
    for specification in specifications:
        actor = specification.get("actor_path", "")
        mesh = specification.get("mesh_asset", "")
        if (not re.fullmatch(r"/Game/[A-Za-z0-9_/]+\.[A-Za-z0-9_]+:PersistentLevel\.StaticMeshActor_\d+", actor)
                or actor in actors or mesh not in body_setups
                or "material_overrides" not in specification):
            raise ValueError("Refresh requires unique exported static-mesh paths and material metadata")
        actors.add(actor)
        meshes.add(mesh)
    for mesh in sorted(meshes):
        body = body_setups[mesh]
        if not re.fullmatch(r"/Game/[A-Za-z0-9_/]+\.[A-Za-z0-9_]+:BodySetup_\d+", body):
            raise ValueError("Expected an explicit packaged BodySetup path")
        commands.append(f"set {body} CollisionTraceFlag CTF_UseComplexAsSimple")
    for specification in specifications:
        component = specification["actor_path"] + ".StaticMeshComponent0"
        commands.extend(["obj dump " + component,
                         f"ke {component} SetMobility Movable", f"ke {component} SetMobility Static",
                         "obj dump " + component])
    commands.extend("obj dump " + body_setups[mesh] for mesh in sorted(meshes))
    return commands


def verify_refreshed_components(log_text, specifications):
    sections = re.split(r"\*\*\* Property dump for object '([^']+)' \*\*\*", log_text)
    dumps = {}
    for name, text in zip(sections[1::2], sections[2::2]):
        dumps.setdefault(name, []).append(text)
    for mesh in {specification["mesh_asset"] for specification in specifications}:
        matches = [name for name in dumps if name.startswith("BodySetup ")
                   and f"/{mesh}.{mesh}:BodySetup_" in name]
        if len(matches) != 1 or "CollisionTraceFlag=CTF_UseComplexAsSimple" not in dumps[matches[0]][-1]:
            raise ValueError("Refreshed mesh collision complexity was not verified")
    receipts = []
    for specification in specifications:
        component = specification["actor_path"] + ".StaticMeshComponent0"
        records = dumps.get("StaticMeshComponent " + component, [])
        if len(records) < 2:
            raise ValueError("Refresh requires before/after dumps of the exact component")
        before = dict(re.findall(r"\]  (\w+)=(.*)", records[0]))
        after = dict(re.findall(r"\]  (\w+)=(.*)", records[-1]))
        for field in ("StaticMesh", "RelativeLocation", "RelativeRotation", "RelativeScale3D", "Mobility"):
            if field not in before or before[field] != after.get(field):
                raise ValueError("Refresh changed the mesh transform or mobility")
        if after["Mobility"] != "Static":
            raise ValueError("Refresh left a component movable")
        expected_materials = specification["material_overrides"]
        if (parse_material_overrides(records[0]) != expected_materials
                or parse_material_overrides(records[-1]) != expected_materials):
            raise ValueError("Refresh changed a per-slot material override")
        receipts.append({"component_path": component, "material_overrides_preserved": True,
                         "transform_preserved": True, "mobility": "Static", "actor_replaced": False})
    return receipts


def replace_tagged_static_mesh(world, specification, pose_factory):
    materials = specification.get("material_overrides")
    allow_appearance_change = specification.get("allow_appearance_change") is True
    if materials is None and not allow_appearance_change:
        raise ValueError("Export per-slot material overrides before replacing a mesh")
    if materials is not None and (not isinstance(materials, (list, tuple)) or
                                  any(value is not None and not isinstance(value, str) for value in materials)):
        raise ValueError("Material overrides must be explicit per-slot asset references")
    if materials and any(value is not None for value in materials) and not allow_appearance_change:
        raise ValueError("This adapter cannot preserve per-slot materials; refresh the original components instead")
    tag = specification["tag"]
    expected_position = specification["position_ned_m"]
    expected_quaternion = specification["quaternion_xyzw"]
    name = specification["replacement_name"]
    if not name.startswith("CGPSN_TRIANGLE_"):
        raise ValueError("Replacement must have an explicit experimental identity")
    pose = checked_tag_pose(world, tag, expected_position, expected_quaternion)
    scale = np.asarray(world.get_object_scale(tag), dtype=float)
    expected_scale = np.asarray(specification["scale"], dtype=float)
    if (scale.shape != (3,) or expected_scale.shape != (3,) or not np.isfinite(scale).all()
            or not np.isfinite(expected_scale).all() or (scale <= 0).any()
            or not np.allclose(scale, expected_scale, atol=1e-5, rtol=0)):
        raise ValueError("Tagged object scale differs from the pinned full-path instance")
    if world.list_objects("^" + name + "$"):
        raise ValueError("Replacement identity already exists")
    spawned = world.spawn_object(name, specification["mesh_asset"], pose_factory(pose), scale.tolist(), False)
    if spawned != name:
        if spawned:
            world.destroy_object(require_unique_object(world, spawned))
        raise RuntimeError("Simulator failed to create the pinned replacement identity")
    try:
        require_unique_object(world, spawned)
        actual = world.get_object_pose(spawned)
        coordinates = np.asarray([actual["translation"][axis] for axis in "xyz"], dtype=float)
        quaternion = np.asarray([actual["rotation"][axis] for axis in "xyzw"], dtype=float)
        if (not np.isfinite(coordinates).all() or not np.isfinite(quaternion).all()
                or np.linalg.norm(coordinates - expected_position) > .001
                or min(np.linalg.norm(quaternion - expected_quaternion),
                       np.linalg.norm(quaternion + expected_quaternion)) > 1e-5
                or not np.allclose(world.get_object_scale(spawned), expected_scale, atol=1e-5, rtol=0)):
            raise RuntimeError("Replacement transform differs from original static instance")
        if world.destroy_object(tag) is not True:
            raise RuntimeError("Original uniquely tagged static instance could not be removed")
    except BaseException:
        world.destroy_object(spawned)
        raise
    return {"original_tag": tag, "replacement_name": spawned, "pose": actual,
            "scale": scale.tolist(), "mesh_asset": specification["mesh_asset"],
            "original_removed": True, "physics_enabled": False,
            "material_overrides_preserved": materials is not None and not any(value is not None for value in materials),
            "appearance_preserved": False,
            "appearance_change_authorized": allow_appearance_change}
