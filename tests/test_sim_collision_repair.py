import copy
from unittest.mock import Mock

import numpy as np
import pytest

from cgpsn.sim_collision_repair import (parse_material_overrides, replace_tagged_static_mesh,
                                       static_mesh_refresh_commands, verify_refreshed_components)
from cgpsn.sim_identity import checked_tag_pose, require_unique_object


def pose():
    return {"translation": dict(x=1., y=2., z=-3.),
            "rotation": dict(x=0., y=0., z=0., w=1.)}


def specification():
    return {"tag": "CGPSN_STALL", "replacement_name": "CGPSN_TRIANGLE_STALL",
            "position_ned_m": [1., 2., -3.], "quaternion_xyzw": [0., 0., 0., 1.],
            "scale": [1., 1., 1.], "mesh_asset": "SM_Stall_01", "material_overrides": []}


@pytest.mark.parametrize("matches", [[], ["Actor", "Actor"], ["Other"], None])
def test_short_name_missing_or_duplicate_fails_closed(matches):
    world = Mock()
    world.list_objects.return_value = matches
    with pytest.raises(ValueError):
        require_unique_object(world, "Actor")
    world.get_object_pose.assert_not_called()


def test_unique_name_is_escaped_and_full_path_is_not_silently_forwarded():
    world = Mock()
    world.list_objects.return_value = ["Actor.1"]
    assert require_unique_object(world, "Actor.1") == "Actor.1"
    world.list_objects.assert_called_once_with(r"^Actor\.1$")
    with pytest.raises(ValueError):
        require_unique_object(world, "/Game/Level.Actor")


@pytest.mark.parametrize("actual", [[1., 20., -3.], [np.nan, 2., -3.]])
def test_wrong_tag_target_cannot_remove_another_object(actual):
    world = Mock()
    wrong = pose()
    wrong["translation"] = dict(zip("xyz", actual))
    world.get_object_pose.return_value = wrong
    with pytest.raises(ValueError):
        replace_tagged_static_mesh(world, specification(), dict)
    world.spawn_object.assert_not_called()
    world.destroy_object.assert_not_called()


def fake_world():
    world = Mock()
    name = specification()["replacement_name"]
    world.get_object_pose.return_value = pose()
    world.get_object_scale.return_value = [1., 1., 1.]
    world.list_objects.side_effect = [[], [name]]
    world.spawn_object.return_value = name
    world.destroy_object.return_value = True
    return world


def test_original_is_removed_only_after_replacement_identity_is_validated():
    world = fake_world()
    result = replace_tagged_static_mesh(world, specification(), dict)
    assert result["original_removed"]
    assert result["physics_enabled"] is False
    events = [event[0] for event in world.method_calls]
    assert events.index("spawn_object") < events.index("destroy_object")
    world.destroy_object.assert_called_once_with("CGPSN_STALL")


def test_replacement_transform_failure_rolls_back_without_removing_original():
    world = fake_world()
    wrong = copy.deepcopy(pose())
    wrong["translation"]["x"] = 10.
    world.get_object_pose.side_effect = [pose(), wrong]
    with pytest.raises(RuntimeError):
        replace_tagged_static_mesh(world, specification(), dict)
    world.destroy_object.assert_called_once_with("CGPSN_TRIANGLE_STALL")


def test_original_removal_failure_cleans_replacement_and_aborts():
    world = fake_world()
    world.destroy_object.side_effect = [False, True]
    with pytest.raises(RuntimeError):
        replace_tagged_static_mesh(world, specification(), dict)
    assert [call.args[0] for call in world.destroy_object.call_args_list] == [
        "CGPSN_STALL", "CGPSN_TRIANGLE_STALL",
    ]


def test_tag_pose_accepts_equivalent_quaternion_sign():
    world = Mock()
    actual = pose()
    actual["rotation"]["w"] = -1.
    world.get_object_pose.return_value = actual
    assert checked_tag_pose(world, "CGPSN_STALL", [1., 2., -3.], [0., 0., 0., 1.]) == actual


def test_wrong_scale_aborts_before_spawning():
    world = fake_world()
    world.get_object_scale.return_value = [2., 1., 1.]
    with pytest.raises(ValueError):
        replace_tagged_static_mesh(world, specification(), dict)
    world.spawn_object.assert_not_called()


@pytest.mark.parametrize("materials", [None, [None, "/Game/MI_Cloth_DarkBlue"]])
def test_unknown_or_nondefault_materials_fail_before_any_scene_mutation(materials):
    world = fake_world()
    spec = specification()
    spec["material_overrides"] = materials
    with pytest.raises(ValueError):
        replace_tagged_static_mesh(world, spec, dict)
    world.spawn_object.assert_not_called()
    world.destroy_object.assert_not_called()


def test_appearance_change_requires_explicit_diagnostic_authorization():
    world = fake_world()
    spec = specification()
    spec.update(material_overrides=[None, "/Game/MI_Cloth_DarkBlue"], allow_appearance_change=True)
    result = replace_tagged_static_mesh(world, spec, dict)
    assert not result["appearance_preserved"]
    assert result["appearance_change_authorized"]


def test_material_parser_keeps_indexed_overrides_ignored_by_scalar_property_parser():
    assert parse_material_overrides("[time]  OverrideMaterials(0)=None\n[time]  OverrideMaterials(1)=/Game/MI_Blue\n") == [None, "/Game/MI_Blue"]
    with pytest.raises(ValueError):
        parse_material_overrides("[time]  OverrideMaterials(1)=/Game/MI_Blue\n")


def refresh_specification():
    return {**specification(), "actor_path": "/Game/Levels/Props.Props:PersistentLevel.StaticMeshActor_321",
            "material_overrides": [None, "/Game/MI_Cloth_Blue"]}


def refresh_log(material="/Game/MI_Cloth_Blue", after_mobility="Static"):
    spec = refresh_specification()
    header = "*** Property dump for object 'StaticMeshComponent " + spec["actor_path"] + ".StaticMeshComponent0' ***\n"
    properties = ("[time]  StaticMesh=SM_Stall_01\n[time]  RelativeLocation=(X=1,Y=2,Z=3)\n"
                  "[time]  RelativeRotation=(Pitch=0,Yaw=0,Roll=0)\n[time]  RelativeScale3D=(X=1,Y=1,Z=1)\n"
                  "[time]  Mobility=Static\n[time]  OverrideMaterials(0)=None\n[time]  OverrideMaterials(1)=/Game/MI_Cloth_Blue\n")
    after = properties.replace("/Game/MI_Cloth_Blue", material).replace("Mobility=Static", "Mobility=" + after_mobility)
    body = ("*** Property dump for object 'BodySetup /Game/Meshes/SM_Stall_01.SM_Stall_01:BodySetup_0' ***\n"
            "[time]  CollisionTraceFlag=CTF_UseComplexAsSimple\n")
    return header + properties + header + after + body


def test_refresh_commands_use_exact_components_without_deleting_or_replacing_materials():
    commands = static_mesh_refresh_commands([refresh_specification()], {
        "SM_Stall_01": "/Game/Meshes/SM_Stall_01.SM_Stall_01:BodySetup_0"})
    assert any("SetMobility Movable" in command for command in commands)
    assert any("SetMobility Static" in command for command in commands)
    assert not any("destroy" in command.lower() or "spawn" in command.lower() or "OverrideMaterials" in command for command in commands)


def test_refresh_verifies_materials_transforms_static_mobility_and_collision_flag():
    receipts = verify_refreshed_components(refresh_log(), [refresh_specification()])
    assert receipts[0]["material_overrides_preserved"]
    assert not receipts[0]["actor_replaced"]


@pytest.mark.parametrize("text", [refresh_log(material="/Game/MI_Brown"),
                                  refresh_log(after_mobility="Movable"),
                                  refresh_log().replace("CTF_UseComplexAsSimple", "CTF_UseDefault"), ""])
def test_unverified_refresh_aborts_before_navigation(text):
    with pytest.raises(ValueError):
        verify_refreshed_components(text, [refresh_specification()])


@pytest.mark.parametrize("actor", ["StaticMeshActor_321", "/Game/Actor,quit", ""])
def test_refresh_rejects_short_names_and_console_injection(actor):
    spec = refresh_specification()
    spec["actor_path"] = actor
    with pytest.raises(ValueError):
        static_mesh_refresh_commands([spec], {"SM_Stall_01": "/Game/Meshes/SM_Stall_01.SM_Stall_01:BodySetup_0"})
