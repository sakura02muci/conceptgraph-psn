import json
import math

import numpy as np
import pytest

from cgpsn.active_navigation import ActiveExplorer, meets_collision_limit, motion_evidence
from cgpsn.progress import NavigationProgress
from cgpsn.diagnostics import save_collision_snapshot
from scripts.run_sim_smoke import _camera_extrinsics


def raw_depth(value=8., cameras=5):
    return {"depth": [np.full((128, 128), value, dtype=np.float32) for _ in range(cameras)],
            "camera_offsets_body": [[0., 0., .4]] * 3 + [[0., 0., 0.]],
            "up_camera_offset_m": .4}


@pytest.mark.parametrize("action", ["forward", "left", "right", "ascend", "descend"])
def test_directions_use_their_actual_cameras(action):
    raw = raw_depth()
    evidence = motion_evidence(raw, action)
    assert evidence["step_m"] == (0.5 if action in ("ascend", "descend") else 1.)
    raw["depth"][evidence["camera_index"]][:] = .2
    assert motion_evidence(raw, action)["step_m"] == 0.


def test_no_up_camera_never_substitutes_horizontal_upper_pixels():
    raw = raw_depth(cameras=4)
    assert motion_evidence(raw, "ascend")["reason"] == "missing_directional_depth"
    assert motion_evidence(raw, "descend")["step_m"] > 0.


@pytest.mark.parametrize("value", [0., -1., np.nan, np.inf])
def test_absent_or_corrupt_depth_rejects(value):
    assert motion_evidence(raw_depth(value), "forward")["step_m"] == 0.


def test_saturated_far_depth_is_explicitly_risk_tagged_not_missing():
    result = motion_evidence(raw_depth(65.), "forward")
    assert result["step_m"] == 1.
    assert result["risk_mode"] == "saturated_far_range"
    assert result["measured_fraction"] == 0.


def test_partial_coverage_uses_only_quarter_metre_probe():
    raw = raw_depth()
    raw["depth"][0][:, ::2] = np.nan
    result = motion_evidence(raw, "forward")
    assert result["step_m"] == .25
    assert result["risk_mode"] == "bounded_partial_coverage"


def test_one_pixel_obstacle_in_body_envelope_is_not_percentiled_away():
    raw = raw_depth()
    raw["depth"][0][64, 64] = .7
    assert motion_evidence(raw, "forward")["step_m"] == 0.


def test_ground_below_body_does_not_become_a_horizontal_wall():
    raw = raw_depth(65.)
    rows, columns = np.mgrid[:128, :128].astype(float)
    lateral = (columns - 63.5) / 64.
    vertical = (rows - 63.5) / 64.
    downward = vertical > .1
    values = raw["depth"][0]
    values[downward] = .30 * np.sqrt(1. + lateral[downward] ** 2 + vertical[downward] ** 2) / vertical[downward]
    assert motion_evidence(raw, "forward")["step_m"] == 1.


def test_vertical_goal_generates_real_descent_and_ascent():
    explorer = ActiveExplorer([0., 0., -5.])
    down = explorer.choose(raw_depth(), [0., 0., -5.], 0., [0., 0., -1.])
    up = explorer.choose(raw_depth(), [0., 0., -5.], 0., [0., 0., -9.])
    assert down["action"] == "descend"
    assert down["endpoint"][2] == -4.5
    assert up["action"] == "ascend"
    assert up["endpoint"][2] == -5.5


def test_seen_side_motion_toward_goal_avoids_turn_then_forward():
    explorer = ActiveExplorer([0., 0., 0.])
    option = explorer.choose(raw_depth(), [0., 0., 0.], 0., [0., 5., 0.])
    assert option["action"] == "right"
    assert option["progress_m"] == 1.


def test_reactive_frontiers_are_hypotheses_not_fake_certified_routes():
    explorer = ActiveExplorer([0., 0., 0.])
    regions = explorer.region_options([], [0., 0., 0.], raw_depth(), 0., visited_regions={}, blocked_regions={})
    assert len(regions) == 3
    assert all(region["navigation_reachable"] is None for region in regions)
    assert all(region["requires_fresh_motion_check"] for region in regions)


def test_observed_candidate_approach_keeps_target_altitude():
    explorer = ActiveExplorer([0., 0., 0.])
    region = {"region_id": "approach_n", "waypoint": [2., 0., 0.], "center": [2., 0., 4.]}
    options = explorer.region_options([region], [0., 0., 0.], raw_depth(), 0., visited_regions={}, blocked_regions={})
    assert options[0]["waypoint"] == [2., 0., 4.]


def test_blocked_horizontal_spawn_can_offer_a_real_vertical_frontier():
    raw = raw_depth()
    for index in range(3):
        raw["depth"][index][:] = .2
    explorer = ActiveExplorer([0., 0., -3.])
    regions = explorer.region_options([], [0., 0., -3.], raw, 0., visited_regions={}, blocked_regions={})
    assert len(regions) == 2
    assert all(region["waypoint"][:2] == [0., 0.] for region in regions)
    assert {region["waypoint"][2] for region in regions} == {-4.5, -1.5}


def test_vertical_intermediate_frontier_can_close_below_old_gap_cutoff():
    explorer = ActiveExplorer([0., 0., -3.])
    option = explorer.choose(raw_depth(), [0., 0., -3.], 0., [0., 0., -2.25], standoff_m=.25)
    assert option["action"] == "descend"
    assert option["step_m"] == .5


def test_altitude_progress_counts_and_does_not_trigger_horizontal_oscillation():
    tracker = NavigationProgress(three_dimensional=True)
    tracker.begin("target:n", [0., 0., 0.], [0., 0., -6.])
    for height in (-5.5, -5., -4.5, -4., -3.5):
        result = tracker.record([0., 0., height])
        assert result["signed_progress_m"] == .5
        assert result["stall_reason"] is None
    assert result["best_distance_m"] == 3.5


def test_up_extrinsics_and_collision_evidence_retain_fifth_camera(tmp_path):
    raw = raw_depth()
    rotation, translation = _camera_extrinsics(4, raw)
    np.testing.assert_allclose(rotation @ [1., 0., 0.], [0., 0., -1.])
    np.testing.assert_allclose(translation, [0., 0., -.4], atol=1e-6)
    save_collision_snapshot(tmp_path, raw, action={"action": "ascend", "step_size": .5})
    saved = json.loads((tmp_path / "metadata.json").read_text())
    assert saved["camera_order"][-1] == "up"
    assert saved["up_camera_offset_m"] == .4
    assert (tmp_path / "camera_4_depth.npy").exists()


@pytest.mark.parametrize("collisions,completed,expected", [(0, 10, True), (4, 10, True), (5, 10, False), (1, 3, False), (0, 0, False)])
def test_collision_constraint_is_at_most_forty_percent_of_full_ten(collisions, completed, expected):
    assert meets_collision_limit(collisions, completed) is expected
