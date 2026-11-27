import math

import numpy as np
import pytest

from cgpsn.motion_safety import assess_horizontal_action
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
from scripts.run_sim_smoke import (
    _assess_fresh_horizontal_probe, _bootstrap_exit_direction, _bootstrap_scan_turns,
    _move_failure_reason, _resolve_local_waypoint,
)


def observed_room():
    local = LocalFreeSpaceMap(resolution_m=.25)
    for column in range(-12, 13):
        for row in range(-12, 13):
            local.free_hits[(column, row)] = 2
    return local


def test_no_obstacles_is_unknown_not_clear():
    local = LocalFreeSpaceMap()
    evidence = local.assess_forward_sweep([0., 0., 0.], 0., 1., .65)
    assert evidence["status"] == "unknown"
    assert evidence["coverage_fraction"] == 0.
    assert not local.forward_sweep_clear([0., 0., 0.], 0., 1., .65)


def test_fully_observed_corridor_makes_progress_possible():
    local = observed_room()
    evidence = local.assess_forward_sweep([0., 0., 0.], 0., 1., .65)
    assert evidence["status"] == "clear"
    assert evidence["coverage_fraction"] == 1.
    assert local.forward_sweep_clear([0., 0., 0.], 0., 1., .65)


def test_one_unknown_cell_in_body_envelope_blocks_even_with_clear_centerline():
    local = observed_room()
    del local.free_hits[(2, 2)]
    evidence = local.assess_forward_sweep([0., 0., 0.], 0., 1., .65)
    assert evidence["status"] == "unknown"
    assert evidence["unknown_cells"] == 1


def test_known_obstacle_takes_precedence_over_unknown_coverage():
    local = LocalFreeSpaceMap(resolution_m=.25)
    local.occupied_hits[(2, 0)] = 3
    assert local.assess_forward_sweep([0., 0., 0.], 0., 1., .65)["status"] == "blocked"


def test_fresh_depth_can_authorize_only_a_short_probe_into_unknown_space():
    local = LocalFreeSpaceMap()
    gate = _assess_fresh_horizontal_probe(local, [0., 0., 0.], 0.,
                                          "forward", 1.0, .65, .8)
    assert gate["allowed"]
    assert gate["step_m"] == .25
    assert gate["evidence"]["status"] == "unknown"


def test_fresh_depth_never_overrides_a_known_occupied_sweep():
    local = LocalFreeSpaceMap()
    local.occupied_hits[(1, 0)] = 3
    gate = _assess_fresh_horizontal_probe(local, [0., 0., 0.], 0.,
                                          "forward", 1.0, .65, 1.0)
    assert not gate["allowed"]
    assert gate["blocked_reason"] == "local_sweep_blocked"


def test_fresh_depth_must_support_the_full_step_in_a_clear_map_corridor():
    local = observed_room()
    gate = _assess_fresh_horizontal_probe(local, [0., 0., 0.], 0.,
                                          "forward", .5, .65, .25)
    assert not gate["allowed"]
    assert gate["blocked_reason"] == "fresh_body_depth_gate"


def test_saturation_does_not_certify_free_space():
    local = LocalFreeSpaceMap()
    local.integrate([np.full((64, 64), 65.535)], [0., 0., 0.], 0.)
    assert local.assess_forward_sweep([0., 0., 0.], 0., 1., .65)["status"] == "unknown"


@pytest.mark.parametrize("start,yaw,travel,radius", [
    ([math.nan, 0., 0.], 0., 1., .65), ([0., 0.], 0., 1., .65),
    ([0., 0., 0.], math.inf, 1., .65), ([0., 0., 0.], 0., -1., .65),
    ([0., 0., 0.], 0., 1., 0.), ([0., 0., 0.], 0., math.nan, .65),
])
def test_invalid_sweeps_fail_closed(start, yaw, travel, radius):
    with pytest.raises(ValueError):
        LocalFreeSpaceMap().assess_forward_sweep(start, yaw, travel, radius)


def test_final_gate_checks_lateral_recovery_direction_and_explicit_distance():
    local = observed_room()
    local.occupied_hits[(0, -5)] = 10
    assert assess_horizontal_action(local, [0., 0., 0.], 0., "left", 1., .3)["status"] == "blocked"
    assert assess_horizontal_action(local, [0., 0., 0.], 0., "right", 1., .3)["status"] == "clear"
    assert assess_horizontal_action(local, [0., 0., 0.], 0., "forward", None, .3)["status"] == "unknown"
    assert assess_horizontal_action(local, [0., 0., 0.], 0., "rotr", 90., .3) is None


def test_receding_escape_still_requires_observed_free_space():
    local = observed_room()
    local.occupied_hits[(-4, 0)] = 10
    assert local.forward_sweep_clear([0., .125, 0.], 0., .5, .65)
    local.free_hits.clear()
    assert local.assess_forward_sweep([0., .125, 0.], 0., .5, .65)["status"] == "unknown"


def test_unknown_sweep_is_not_misreported_as_a_known_obstacle_or_finish():
    assert _move_failure_reason(blocked_reasons=["local_sweep_unknown"]) == "swept_volume_unknown"


def test_unknown_nearfield_gets_bounded_scan_even_with_three_cameras():
    turns = _bootstrap_scan_turns(LocalFreeSpaceMap(), [0., 0., 0.], .65,
                                  multiview_detection=True, parameters={})
    assert len(turns) == 8
    assert sum(turns) == 360.


def test_covered_nearfield_does_not_repeat_unneeded_full_scan():
    turns = _bootstrap_scan_turns(observed_room(), [0., 0., 0.], .65,
                                  multiview_detection=True, parameters={})
    assert turns == []


def test_bootstrap_uses_measured_side_exit_and_respects_probe_and_occupied_map():
    local = LocalFreeSpaceMap()
    raw = {"state": {"orientation": [0, 0, 0, 1]},
           "depth": [np.full((100, 100), np.nan), np.full((100, 100), 65.535)]}
    def exit_direction(probe):
        return _bootstrap_exit_direction(local, [0., 0., 0.], raw, .65, .45, 1.25,
                                         allow_unknown_probe=probe)
    assert exit_direction(True) is None
    raw['depth'][1][:] = 4.
    assert exit_direction(False) is None
    assert exit_direction(True) == 'left'
    local.occupied_hits[(0, -1)] = 10
    assert exit_direction(True) is None


def test_route_search_uses_a_safe_first_edge_instead_of_rejecting_the_whole_route():
    local = observed_room()
    start = [.125, .125, 0.]
    desired = [1.625, .125, 0.]
    del local.free_hits[(3, 0)]
    assert not local.forward_sweep_clear(start, 0., .25, local.body_radius_m)
    plan = _resolve_local_waypoint(local, start, desired, max_snap_m=.1)
    assert plan["used"]
    first = plan["path"][0]
    delta = np.asarray(first[:2]) - np.asarray(start[:2])
    assert local.forward_sweep_clear(start, math.atan2(delta[1], delta[0]),
                                     float(np.linalg.norm(delta)), local.body_radius_m)
    assert first != [.375, .125, 0.]


def test_route_search_does_not_invent_an_exit_from_an_unobserved_start():
    local = observed_room()
    start = [.125, .125, 0.]
    del local.free_hits[(0, 1)]
    plan = _resolve_local_waypoint(local, start, [1.625, .125, 0.], max_snap_m=.1)
    assert not plan["used"]
