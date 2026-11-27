import math
import unittest

import numpy as np

from cgpsn.depth_safety import projected_horizontal_clearance
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
from scripts.run_sim_smoke import _clearance_limited_step


def room_depth(wall_x=6., floor_z=.60, ceiling_z=-10., size=160):
    """Analytic ray intersections with planes in root-relative NED metres."""
    y, x = np.mgrid[:size, :size].astype(float)
    py, pz = (x - (size-1)/2)/(size/2), (y - (size-1)/2)/(size/2)
    norm = np.sqrt(1 + py**2 + pz**2)
    forward, down = 1/norm, pz/norm
    depth = (wall_x - .55)/forward
    with np.errstate(divide='ignore', invalid='ignore'):
        floor = np.where(down > 0, (floor_z - .08)/down, np.inf)
        ceiling = np.where(down < 0, (ceiling_z - .08)/down, np.inf)
    return np.minimum(np.minimum(depth, floor), ceiling).astype(np.float32)


class ProjectedDepthTests(unittest.TestCase):
    def test_low_ground_outside_envelope_does_not_block_open_forward_path(self):
        depth = room_depth()
        self.assertLess(float(np.percentile(depth[16:144, 40:120], 2)), 1.)
        result = projected_horizontal_clearance(depth)
        self.assertGreater(result['clearance_m'], 1.75)
        self.assertEqual(_clearance_limited_step(result['clearance_m'], .5,
                                                reserve_m=1.25), .5)

    def test_ground_inside_vertical_envelope_still_blocks_motion(self):
        result = projected_horizontal_clearance(room_depth(floor_z=.25))
        self.assertLess(result['clearance_m'], 1.)

    def test_low_ceiling_is_not_discarded(self):
        result = projected_horizontal_clearance(room_depth(ceiling_z=-.25))
        self.assertLess(result['clearance_m'], 1.)

    def test_wall_clearance_is_measured_from_root_not_offset_camera(self):
        result = projected_horizontal_clearance(room_depth(wall_x=1.3))
        self.assertAlmostEqual(result['clearance_m'], 1.3, places=5)

    def test_one_pixel_thin_obstacle_cannot_hide_in_percentile(self):
        depth = room_depth()
        depth[80,80] = .2
        result = projected_horizontal_clearance(depth)
        self.assertLess(result['clearance_m'], .76)

    def test_saturated_sky_does_not_authorize_motion(self):
        for value in (65.535, 100., float('nan'), 0.):
            with self.subTest(value=value):
                self.assertIsNone(projected_horizontal_clearance(
                    np.full((160,160), value, dtype=np.float32))['clearance_m'])

    def test_sparse_measured_patch_in_unknown_corridor_is_rejected(self):
        depth = np.full((160,160), 65.535, dtype=np.float32)
        depth[78:82,78:82] = 5.
        self.assertIsNone(projected_horizontal_clearance(depth)['clearance_m'])

    def test_minor_unknown_area_cannot_hide_known_close_obstacle(self):
        depth = room_depth()
        depth[50:60,50:60] = 65.535
        depth[80,80] = .25
        self.assertLess(projected_horizontal_clearance(depth)['clearance_m'], .81)

    def test_map_does_not_flatten_far_ground_returns_into_near_xy_walls(self):
        m = LocalFreeSpaceMap(body_radius_m=.65)
        m.integrate([room_depth()], [0.,0.,0.], 0.,
                    camera_offsets_body=[(.55,0.,.08)])
        near = [c for c in m.occupied_hits if math.hypot(*m.cell_to_world(c,0.)[:2]) < 3.]
        self.assertFalse(near)
        self.assertNotEqual(m.assess_forward_sweep([0.,0.,0.], 0., .5, .65)["status"], "blocked")

    def test_altitude_change_invalidates_old_occupancy_slice(self):
        m = LocalFreeSpaceMap()
        m.integrate([room_depth()], [0.,0.,0.], 0.)
        m.occupied_hits[(999,999)] = 2
        m.integrate([room_depth()], [0.,0.,-1.], 0.)
        self.assertNotIn((999,999), m.occupied_hits)
        self.assertEqual(m.flight_level_m, -1.)

    def test_escape_can_leave_cell_padding_but_never_enter_body_clearance(self):
        m = LocalFreeSpaceMap(resolution_m=.5, body_radius_m=.65)
        for column in range(-6, 7):
            for row in range(-6, 7):
                m.free_hits[(column, row)] = 1
        m.occupied_hits[(-2,0)] = 2
        start = [.1,.25,0.]  # obstacle centre (-.75,.25): 0.85m away
        self.assertTrue(m.forward_sweep_clear(start, 0., .5, clearance_m=.65))
        self.assertFalse(m.forward_sweep_clear(start, math.pi, .5, clearance_m=.65))
        m.occupied_hits.clear()
        m.occupied_hits[(-1,0)] = 2  # 0.35m away, within configured body radius
        self.assertFalse(m.forward_sweep_clear(start, 0., .5, clearance_m=.65))
