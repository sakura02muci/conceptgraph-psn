import numpy as np
import pytest

from cgpsn.camera_rig import camera_offsets_body, horizontal_camera_parameters
from scripts.run_sim_smoke import (_camera_extrinsics, _front_clearance_profile_m,
                                   _integrate_local_space, _side_clearance_profile_m)
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap


def centered_raw():
    return {"camera_offsets_body": [[0., 0., .08]] * 3 + [[0., 0., 0.]],
            "state": {"orientation": [0., 0., 0., 1.]},
            "depth": [np.full((128, 128), 4., dtype=np.float32)] * 4}


def test_centered_rig_is_used_by_graph_map_and_depth_gate():
    raw = centered_raw()
    for index in range(3):
        assert np.allclose(_camera_extrinsics(index, raw)[1], [0., 0., .08])
        assert horizontal_camera_parameters(raw, index)["camera_forward_m"] == 0.
    assert _front_clearance_profile_m(raw)["center"] < _front_clearance_profile_m({"depth": raw["depth"]})["center"]
    assert _side_clearance_profile_m(raw)["left"] < _side_clearance_profile_m({"depth": raw["depth"]})["left"]
    local = LocalFreeSpaceMap()
    _integrate_local_space(local, {"raw": raw, "pose": [.1, .1, 0.]})
    assert local.free_hits[(0, -1)] > 0
    assert local.free_hits[(0, 1)] > 0


@pytest.mark.parametrize("offsets", [[], [[0., 0., 0.]] * 3, [[0., 0., np.nan]] * 4,
                                     [[.1, .1, 0.]] * 4])
def test_invalid_declared_rig_does_not_silently_use_default(offsets):
    with pytest.raises(ValueError):
        camera_offsets_body({"camera_offsets_body": offsets})


def test_default_rig_preserves_existing_sensor_mounts():
    assert np.allclose(camera_offsets_body()[0], [.55, 0., .08])
    assert horizontal_camera_parameters({}, 1)["camera_forward_m"] == .55


def test_lowered_rig_uses_real_vertical_offset_and_zero_axial_offset():
    raw = centered_raw()
    raw["camera_offsets_body"] = [[0., 0., .4]] * 3 + [[0., 0., 0.]]
    rows, columns = np.mgrid[:128, :128].astype(float)
    depth = 3. * np.sqrt(1. + ((columns - 63.5) / 64.) ** 2 + ((rows - 63.5) / 64.) ** 2)
    raw["depth"] = [depth] * 4
    assert _camera_extrinsics(0, raw)[1][2] == pytest.approx(.4)
    assert _front_clearance_profile_m(raw)["center"] == pytest.approx(3., abs=1e-5)
    assert _side_clearance_profile_m(raw)["left"] == pytest.approx(3., abs=1e-5)
