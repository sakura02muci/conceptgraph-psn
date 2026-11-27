import numpy as np
import pytest

from experiments.collision_identity_20261113.analyze import (
    component_transform, convex_elements, convex_planes, parse_dumps, ray_interval, vector,
)


def cube():
    vertices = np.asarray([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
                           [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]], dtype=float)
    faces = np.asarray([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7],
                        [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                        [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    return vertices, faces


def test_full_paths_preserve_same_short_names_and_source_lines():
    text = ("*** Property dump for object 'Actor /LevelA.Actor_77' ***\n"
            "[  0]  Mesh=Temple\n"
            "*** Property dump for object 'Actor /LevelB.Actor_77' ***\n"
            "[  0]  Mesh=Lamp\n")
    dumps = parse_dumps(text)
    assert len(dumps) == 2
    assert dumps["Actor /LevelA.Actor_77"]["properties"]["Mesh"] == "Temple"
    assert dumps["Actor /LevelB.Actor_77"]["properties"]["Mesh"] == "Lamp"
    assert dumps["Actor /LevelB.Actor_77"]["line"] == 3


def test_exported_convex_vertices_and_indices_are_not_replaced_by_bounds():
    geometry = ("(ConvexElems=((VertexData=((X=0,Y=0,Z=0),(X=1,Y=0,Z=0),"
                "(X=0,Y=1,Z=0),(X=0,Y=0,Z=1)),IndexData=(0,1,2,0,1,3,0,2,3,1,2,3),"
                "ElemBox=()))")
    elements = convex_elements(geometry)
    assert len(elements) == 1
    assert elements[0][0].shape == (4, 3)
    assert elements[0][1].shape == (4, 3)


@pytest.mark.parametrize("geometry", ["VertexData=malformed", "Transform=nonidentity",
                                      "VertexData=((X=0,Y=0,Z=0)),IndexData=(0,1,2),ElemBox="])
def test_incomplete_or_unsupported_export_fails_closed(geometry):
    with pytest.raises(ValueError):
        convex_elements(geometry)


def test_plane_winding_is_corrected_without_changing_geometry():
    vertices, faces = cube()
    normals, constants = convex_planes(vertices, faces)
    assert (normals @ [.5, .5, .5] + constants).max() < 0
    assert (normals @ [1., .5, .5] + constants).max() == pytest.approx(0.)
    assert (normals @ [1.2, .5, .5] + constants).max() == pytest.approx(.2)


def test_ray_interval_measures_entry_and_exit_of_actual_convex_volume():
    normals, constants = convex_planes(*cube())
    assert ray_interval([-1, .5, .5], [2, 0, 0], normals, constants) == pytest.approx([1, 2])
    assert ray_interval([.5, .5, .5], [1, 0, 0], normals, constants) == pytest.approx([0, .5])
    assert ray_interval([-1, 2, .5], [1, 0, 0], normals, constants) is None
    assert ray_interval([-1, .5, .5], [-1, 0, 0], normals, constants) is None


@pytest.mark.parametrize("direction", [[0, 0, 0], [np.nan, 0, 0], [np.inf, 0, 0]])
def test_invalid_rays_do_not_produce_nan_intersections(direction):
    normals, constants = convex_planes(*cube())
    with pytest.raises(ValueError):
        ray_interval([0, 0, 0], direction, normals, constants)


def test_component_yaw_transform_uses_exported_origin_and_scale():
    properties = {"AttachParent": "None", "RelativeRotation": "(Pitch=0,Yaw=90,Roll=0)",
                  "RelativeScale3D": "(X=2,Y=2,Z=2)", "RelativeLocation": "(X=100,Y=200,Z=300)"}
    origin, rotation, scale = component_transform(properties)
    np.testing.assert_allclose(([1, 0, 0]*scale) @ rotation.T + origin, [100, 202, 300])
    properties["AttachParent"] = "Parent"
    with pytest.raises(ValueError):
        component_transform(properties)


@pytest.mark.parametrize("value", ["(X=nan,Y=0,Z=0)", "(X=1e999,Y=0,Z=0)", "(X=1,Y=2)"])
def test_invalid_coordinate_vectors_are_rejected(value):
    with pytest.raises(ValueError):
        vector(value)
