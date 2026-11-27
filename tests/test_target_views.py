import math

import numpy as np
import pytest

from cgpsn.target_views import (confirmation_turns, segment_outside_target,
                               select_confirmation_viewpoint)
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap


def room():
    local = LocalFreeSpaceMap(resolution_m=.25, body_radius_m=.65)
    for column in range(-24, 25):
        for row in range(-24, 25):
            local.free_hits[(column, row)] = 2
    return local


def test_confirmation_views_are_bounded_and_default_pair_restores_heading():
    assert confirmation_turns(2) == [-45., 45.]
    assert len(confirmation_turns(100)) == 5
    assert confirmation_turns(0) == []


def test_uncertainty_envelope_checks_entire_segment_not_just_endpoint():
    assert not segment_outside_target([-2, 0, 0], [2, 0, 0], [0, 0, 0], 1.)
    assert segment_outside_target([2, 0, 0], [2, 2, 0], [0, 0, 0], 1.5)
    assert not segment_outside_target([math.nan, 0, 0], [2, 2, 0], [0, 0, 0], 1.5)


def test_new_confirmation_view_has_parallax_and_preserves_standoff():
    selected = select_confirmation_viewpoint(room(), [2., 0., 0.], [0., 0., 0.], 1.5, [[2., 0., 0.]])
    assert selected is not None
    endpoint = selected["waypoint"]
    assert np.linalg.norm(np.asarray(endpoint[:2]) - [2., 0.]) >= .75
    assert abs(math.atan2(endpoint[1], endpoint[0])) >= math.radians(20.)
    assert np.linalg.norm(endpoint[:2]) >= 1.5


def test_unknown_space_and_unreachable_views_do_not_authorize_motion():
    local = LocalFreeSpaceMap()
    assert select_confirmation_viewpoint(local, [2, 0, 0], [0, 0, 0], 1.5, [[2, 0, 0]]) is None


@pytest.mark.parametrize("standoff", [math.nan, math.inf, -1.])
def test_invalid_standoff_fails_closed(standoff):
    assert select_confirmation_viewpoint(room(), [2, 0, 0], [0, 0, 0], standoff, [[2, 0, 0]]) is None


def test_view_planner_does_not_shrink_uncertainty_to_find_a_route():
    assert select_confirmation_viewpoint(room(), [2, 0, 0], [0, 0, 0], 3., [[2, 0, 0]]) is None
