import math

import pytest
import numpy as np

from cgpsn.route_execution import exploration_standoff, grounded_descent, select_route_action
from cgpsn.progress import NavigationProgress


class FreeMap:
    def __init__(self, clear=True):
        self.clear = clear
        self.calls = []

    def forward_sweep_clear(self, pose, heading, step, clearance_m):
        self.calls.append((pose, heading, step, clearance_m))
        return self.clear


def test_intermediate_observation_pose_is_not_a_semantic_arrival():
    assert exploration_standoff(.75, {"semantic_anchor_reached": False}) == .15
    assert exploration_standoff(.75, {"semantic_anchor_reached": True}) == .75
    assert exploration_standoff(.75, {}) == .75


def test_lateral_route_executes_without_two_turns():
    local = FreeMap()
    option = select_route_action([0, 0, 0], 0, [0, 3, 0],
        {"forward": None, "right": 5, "left": None}, local,
        standoff_m=.15, reserve_m=1.25, radius_m=.65)
    assert option["action"] == "right"
    assert option["step_m"] == 1
    assert option["yaw_rad"] == math.pi / 2
    assert local.calls[0][-1] == .65


@pytest.mark.parametrize("clearances", [{}, {"forward": None}, {"forward": float('nan')},
                                        {"forward": 1.30}, {"forward": 65.}])
def test_unknown_insufficient_or_unmapped_corridor_cannot_move(clearances):
    assert select_route_action([0, 0, 0], 0, [3, 0, 0], clearances, FreeMap(False),
        standoff_m=.15, reserve_m=1.25, radius_m=.65) is None


def test_step_preserves_normal_skill_reserve():
    option = select_route_action([0, 0, 0], 0, [3, 0, 0], {"forward": 1.8}, FreeMap(),
        standoff_m=.15, reserve_m=1.25, radius_m=.65)
    assert option["step_m"] == pytest.approx(.55)


def test_sideways_escape_that_moves_away_is_not_progress():
    assert select_route_action([0, 0, 0], 0, [3, 0, 0], {"right": 9., "left": 9.}, FreeMap(),
        standoff_m=.15, reserve_m=1.25, radius_m=.65) is None


def test_zero_action_partial_progress_is_bounded():
    tracker = NavigationProgress(max_idle_skills=2)
    tracker.begin("target:basket", [5, 0, 0], [0, 0, 0])
    assert tracker.finish_skill("partial_progress", actions_executed=0, goal_reached=False) == "partial_progress"
    assert tracker.finish_skill("partial_progress", actions_executed=0, goal_reached=False) == "navigation_noop"


def test_real_actions_reset_idle_streak_and_real_arrival_is_not_stalled():
    tracker = NavigationProgress(max_idle_skills=2)
    tracker.begin("region:r", [5, 0, 0], [0, 0, 0])
    tracker.finish_skill("partial_progress", actions_executed=0, goal_reached=False)
    tracker.finish_skill("partial_progress", actions_executed=1, goal_reached=False)
    assert tracker.finish_skill("partial_progress", actions_executed=0, goal_reached=False) != "navigation_noop"
    assert tracker.finish_skill("arrived", actions_executed=0, goal_reached=True) == "arrived"


def test_default_does_not_enable_candidate_noop_guard():
    tracker = NavigationProgress()
    tracker.begin("region:r", [5, 0, 0], [0, 0, 0])
    for _ in range(6):
        assert tracker.finish_skill("partial_progress", actions_executed=0, goal_reached=False) == "partial_progress"


def descent_fixture(depth_value=5.):
    return ({"depth": [np.full((100, 100), depth_value)] * 4},
            {"node_id": "observed", "centroid": [2., 0., -.5], "observations": 3,
             "confidence": .6, "uncertainty_m": .1})


def test_grounded_descent_uses_down_camera_and_full_vertical_reserve():
    raw, candidate = descent_fixture()
    proposal = grounded_descent(raw, [0, 0, -5], candidate, reserve_m=1.75, radius_m=.65)
    assert proposal["action"] == "descend"
    assert proposal["step_m"] == .25
    assert proposal["clearance_reserve_m"] == 1.75
    assert proposal["down_depth_evidence"]["valid_fraction"] == 1


@pytest.mark.parametrize("value", [float('nan'), 70., .8, 1.8])
def test_grounded_descent_refuses_unknown_or_close_floor(value):
    raw, candidate = descent_fixture(value)
    assert grounded_descent(raw, [0, 0, -5], candidate, reserve_m=1.75, radius_m=.65) is None


def test_horizontal_bands_cannot_substitute_for_down_camera():
    raw, candidate = descent_fixture()
    raw["depth"] = raw["depth"][:3]
    assert grounded_descent(raw, [0, 0, -5], candidate, reserve_m=1.75, radius_m=.65) is None


def test_descent_needs_stable_observed_candidate_below_not_above():
    raw, candidate = descent_fixture()
    candidate["observations"] = 1
    assert grounded_descent(raw, [0, 0, -5], candidate, reserve_m=1.75, radius_m=.65) is None
    candidate["observations"] = 3
    assert grounded_descent(raw, [0, 0, 0], candidate, reserve_m=1.75, radius_m=.65) is None
