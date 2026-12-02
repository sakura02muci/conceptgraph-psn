import unittest
import math
import json
import tempfile
from pathlib import Path
import numpy as np

from cgpsn import (ConceptGraphPSNAgent, FallbackPlanner, GlobalMapMemory, HeuristicPlanner,
                   JsonLLMPlanner, RetryingPlanner, SceneGraphTargetPlanner, SkillLibrary)
from cgpsn.motion import bounded_translation, turn_toward, yaw_from_quaternion_xyzw
from cgpsn.map_memory import _tokens
from cgpsn.skills import outcome_reward
from scripts.audit_pilot import _grounding_audit
from scripts.run_sim_smoke import (_clearance_limited_step, _forward_step_cap,
                                   _arrival_threshold,
                                   _target_standoff,
                                   _executable_target_options,
                                   _bounded_vertical_moves,
                                   _move_failure_reason, _sweep_guard_enabled,
                                   _front_clearance_m, _front_clearance_profile_m,
                                   _directional_clearance, _side_clearance_profile_m,
                                   _lateral_escape_choice, _angled_heading_candidates,
                                   _camera_extrinsics, _fresh_target_evidence,
                                   _integrate_local_space,
                                   _navigation_region_options,
                                   _safe_route_lookahead,
                                   _resolve_target_image,
                                   _resolve_local_waypoint,
                                   _vertical_clearance_m, _vertical_clearance_profile_m,
                                   _vertical_escape_choice)
from scripts.run_sim_smoke import (
    _assess_fresh_horizontal_probe, _bounded_unknown_probe_step, _reobserved_motion_cap,
)
from scripts.run_pilot_eval import (_matches_run_configuration, _summarize,
                                    _termination_reason, _classify_runner_failure,
                                    _action_counts,
                                    _model_transport_failed,
                                    _failure_summary)


def graph_with(label="tree", confidence=0.8):
    return {"nodes": [{
        "node_id": "node_1", "label": label, "caption": "", "centroid": [10.0, 0.0, 2.0],
        "confidence": confidence, "observations": 3, "state": "confirmed",
        "localization_uncertainty": 0.5, "metadata": {},
    }], "edges": []}


class InitialAgentTests(unittest.TestCase):
    def test_collision_reward_is_small_and_configurable(self):
        self.assertEqual(outcome_reward(True, False), 1.0)
        self.assertAlmostEqual(outcome_reward(False, True), -0.1)
        self.assertAlmostEqual(outcome_reward(False, True, collision_penalty=0.5), -0.5)
        self.assertAlmostEqual(outcome_reward(True, True), 0.9)
        with self.assertRaises(ValueError):
            outcome_reward(False, True, collision_penalty=1.1)

    def test_online_motion_reward_is_available_to_the_next_planner_step(self):
        memory = GlobalMapMemory()
        memory.record_motion_feedback(action="rotl", progress_m=0.0, reward=-0.01)
        memory.record_motion_feedback(action="rotl", progress_m=0.0, reward=-0.11,
                                      collision=True)
        view = memory.view(graph_with(), [0, 0, 2], "find tree")
        self.assertEqual(view.motion_feedback["turn_streak"], 2)
        self.assertEqual(view.motion_feedback["collision_count"], 1)
        self.assertAlmostEqual(view.motion_feedback["reward_sum"], -0.12)
        self.assertEqual(len(view.motion_feedback["last_actions"]), 2)
        memory.record_skill_feedback(skill="confirm_target", reward=1.0,
                                     success=True, collision=False)
        self.assertEqual(
            memory.view(graph_with(), [0, 0, 2], "find tree").motion_feedback[
                "last_skill_outcome"
            ],
            {"skill": "confirm_target", "reward": 1.0,
             "success": True, "collision": False},
        )

    def test_llm_planner_prompt_explains_online_turn_feedback(self):
        from scripts.run_sim_smoke import MapPlanningClient
        messages = MapPlanningClient._messages({
            "map": {"motion_feedback": {"turn_streak": 3, "translation_m": 0.0}}
        })
        self.assertIn("turn_streak", messages[0]["content"])
        self.assertIn("waypoint progress", messages[0]["content"])

    def test_online_local_options_explain_ids_without_attaching_global_graph(self):
        memory = GlobalMapMemory()
        memory.mark_scan_complete()
        view = memory.view(graph_with(), [0,0,2], 'find chair')
        seen = []
        planner = JsonLLMPlanner(lambda p: (seen.append(p) or json.dumps({
            'skill': 'explore_region', 'region_id': view.regions[0]['region_id']})))
        planner.set_observation({'rgb': [], 'depth': []})
        planner.choose('find chair', view)
        payload = seen[0]
        self.assertNotIn('map', payload)
        self.assertNotIn('navigation_map', payload)
        self.assertEqual(payload['navigation_options']['regions'][0]['labels'], ['tree'])
        self.assertEqual(payload['navigation_options']['regions'][0]['id'],
                         payload['allowed_region_ids'][0])
        self.assertNotIn('waypoint', payload['navigation_options']['regions'][0])
        self.assertNotIn('initial_scan', payload['allowed_skills'])
        self.assertNotIn('initial_scan', [s['name'] for s in payload['skills']])

    def test_model_cannot_repeat_initial_scan_after_bootstrap(self):
        memory = GlobalMapMemory()
        memory.mark_scan_complete()
        view = memory.view(graph_with(), [0,0,2], 'find chair')
        planner = JsonLLMPlanner(lambda p: '{"skill":"initial_scan"}')
        with self.assertRaises(ValueError):
            planner.choose('find chair', view)

    def test_llm_prompt_can_disable_numeric_reward_feedback(self):
        from scripts.run_sim_smoke import MapPlanningClient
        messages = MapPlanningClient._messages({
            "online_reward_feedback_enabled": False,
            "map": {"motion_feedback": {
                "turn_streak": 2, "translation_m": 1.0,
                "reward_sum": 3.5, "last_skill_outcome": {"reward": 1.0},
            }},
        })
        prompt = messages[0]["content"]
        self.assertIn("Ignore all numeric reward fields", prompt)
        self.assertIn("ordinary state and safety feedback", prompt)

    def test_next_online_decision_receives_reward_from_prior_actions(self):
        requests = []

        def request(payload):
            requests.append(payload)
            region_id = payload["allowed_region_ids"][0]
            return json.dumps({"skill": "explore_region", "region_id": region_id})

        memory = GlobalMapMemory(cell_size_m=5)
        skills = SkillLibrary()
        agent = ConceptGraphPSNAgent(memory, skills, JsonLLMPlanner(request))
        agent.record_motion_feedback(action="rotl", progress_m=0.0, reward=-0.01)
        agent.record_motion_feedback(action="rotl", progress_m=0.0, reward=-0.01)
        agent.decide(graph_with(), [0, 0, 2], "find chair")
        feedback = requests[0]["map"]["motion_feedback"]
        self.assertEqual(feedback["turn_streak"], 2)
        self.assertEqual(len(feedback["last_actions"]), 2)

    def test_pilot_rotation_metrics_count_actions(self):
        self.assertEqual(_action_counts({"action_trace": [
            {"action": "rotl"}, {"action": "forward"}, {"action": "rotr"},
        ]}), (2, 1))
        summary = _summarize([{
            "task_success": False, "collision": False, "action_count": 3,
            "turn_action_count": 2, "translation_action_count": 1,
        }], budget=10)
        self.assertEqual(summary["mean_turn_action_count"], 2)
        self.assertEqual(summary["mean_translation_action_count"], 1)
        self.assertAlmostEqual(summary["turn_action_fraction"], 2 / 3)

    def test_episode_retries_distinguish_model_outage_from_navigation_failure(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'episode.log'
            for text, expected in (
                ('RuntimeError: LLM connection failed: Connection refused', True),
                ('LLM HTTP error 502: upstream unavailable', True),
                ('LLM HTTP error 401: invalid key', False),
                ('planner selected an unknown target ID', False),
                ('CUDA out of memory', False),
                ('termination_reason=planner_finish', False),
            ):
                p.write_text(text)
                self.assertEqual(_model_transport_failed(p), expected)

    def test_target_image_resolver_uses_explicit_reference_crop(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "target_crops"
            image = root / "N_Island_0" / "traj" / "annotations" / "images" / "object_5070.png"
            image.parent.mkdir(parents=True)
            image.write_bytes(b"png")
            resolved = _resolve_target_image(
                {"map_name": "N_Island_0", "target_image": "object_5070.png"}, root
            )
            self.assertEqual(resolved, image.resolve())

    def test_local_waypoint_uses_connected_free_pose_and_preserves_altitude(self):
        class StubLocalMap:
            def resolve_observation_path(self, start, desired, *, max_snap_m, max_path_m):
                self.arguments = (start, desired, max_snap_m, max_path_m)
                return [np.asarray([2.0, 1.0, 99.0])], 3.5

        local_map = StubLocalMap()
        plan = _resolve_local_waypoint(local_map, [0.0, 0.0, 4.0], [5.0, 0.0, 7.0])
        self.assertTrue(plan["used"])
        self.assertEqual(plan["waypoint"], [2.0, 1.0, 7.0])
        self.assertEqual(plan["path_length_m"], 3.5)
        self.assertAlmostEqual(plan["snap_distance_m"], math.sqrt(10.0), places=3)

    def test_local_waypoint_falls_back_when_no_connected_free_pose_exists(self):
        class StubLocalMap:
            def resolve_observation_path(self, *_args, **_kwargs):
                return None

        plan = _resolve_local_waypoint(StubLocalMap(), [0.0, 0.0, 4.0], [5.0, 0.0, 7.0])
        self.assertFalse(plan["used"])
        self.assertEqual(plan["reason"], "no_connected_free_pose")
        self.assertEqual(plan["waypoint"], [5.0, 0.0, 7.0])

    def test_navigation_options_replace_semantic_anchor_with_connected_pose(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=1.0, body_radius_m=0.1)
        for x in range(5):
            local_map.free_hits[(x, 0)] = 1
        local_map.visited.add((0, 0))
        options = _navigation_region_options(
            local_map, [0.5, 0.5, 2.0], [{
                "region_id": "region_semantic", "waypoint": [4.5, 0.5, 2.0],
                "distance_m": 4.0, "distance_eligible": True,
                "blocked": False, "visit_count": 0, "labels": ["window"],
                "map_quality": 0.8,
            }], max_path_m=8.0, frontier_limit=1,
        )
        semantic = next(item for item in options
                        if item["region_id"] == "region_semantic")
        self.assertTrue(semantic["navigation_reachable"])
        self.assertIn(semantic["navigation_kind"], {
            "reachable_semantic_region", "progressive_semantic_approach"
        })
        self.assertTrue(semantic["semantic_anchor_reached"] or
                        semantic["navigation_kind"] == "progressive_semantic_approach")
        self.assertGreater(semantic["route_cost_m"], 0.0)

    def test_navigation_options_exclude_blocked_semantic_regions(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=1.0, body_radius_m=0.1)
        for x in range(5):
            local_map.free_hits[(x, 0)] = 1
        local_map.visited.add((0, 0))
        options = _navigation_region_options(
            local_map, [0.5, 0.5, 2.0], [{
                "region_id": "region_blocked", "waypoint": [4.5, 0.5, 2.0],
                "distance_m": 4.0, "distance_eligible": True,
                "blocked": False, "visit_count": 0,
            }], max_path_m=8.0, frontier_limit=1,
            blocked_regions={"region_blocked": "repeated_swept_volume_blocked"},
        )
        self.assertNotIn("region_blocked", {item["region_id"] for item in options})

    def test_navigation_options_exclude_disconnected_region_and_add_reachable_frontier(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=1.0, body_radius_m=0.1)
        for x in range(4):
            local_map.free_hits[(x, 0)] = 1
        local_map.free_hits[(10, 0)] = 1
        local_map.visited.add((0, 0))
        options = _navigation_region_options(
            local_map, [0.5, 0.5, 2.0], [{
                "region_id": "disconnected", "waypoint": [10.5, 0.5, 2.0],
                "distance_m": 10.0, "distance_eligible": True,
                "blocked": False, "visit_count": 0, "labels": ["table"],
                "map_quality": 0.8,
            }], max_path_m=12.0, frontier_limit=2,
        )
        semantic = next(item for item in options if item["region_id"] == "disconnected")
        self.assertEqual(semantic["navigation_kind"], "progressive_semantic_approach")
        self.assertTrue(semantic["navigation_reachable"])
        self.assertLess(semantic["waypoint"][0], 10.5)
        frontiers = [item for item in options
                     if item["navigation_kind"] == "reachable_frontier"]
        self.assertTrue(frontiers)
        self.assertTrue(all(item["frontier_unknown_neighbors"] >= 2
                            for item in frontiers))
        for index, first in enumerate(frontiers):
            for second in frontiers[index + 1:]:
                self.assertGreaterEqual(
                    math.dist(first["waypoint"][:2], second["waypoint"][:2]), 2.5
                )

    def test_progressive_local_waypoint_uses_directional_route(self):
        class StubLocalMap:
            def advance_toward_path(self, start, desired, *, max_progress_m):
                self.max_progress_m = max_progress_m
                return [np.asarray([1.0, 0.0, 4.0]), np.asarray([2.0, 0.0, 4.0])], 2.0

        plan = _resolve_local_waypoint(
            StubLocalMap(), [0.0, 0.0, 4.0], [5.0, 0.0, 7.0], progressive=True
        )
        self.assertTrue(plan["used"])
        self.assertEqual(plan["path"][-1], [2.0, 0.0, 7.0])

    def test_local_space_integration_records_observed_frame(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=0.5, max_range_m=8.0, body_radius_m=0.5)
        raw = {"depth": [np.full((32, 32), 5.0, dtype=np.float32)],
               "state": {"orientation": [0.0, 0.0, 0.0, 1.0]}}
        _integrate_local_space(local_map, {"raw": raw, "pose": [0.0, 0.0, 3.0]})
        self.assertEqual(local_map.frames_integrated, 1)
        self.assertGreater(len(local_map.free_hits), 0)

    def test_local_space_integration_accepts_front_side_and_down_depths(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=0.5, max_range_m=8.0, body_radius_m=0.5)
        raw = {"depth": [np.full((32, 32), 5.0, dtype=np.float32) for _ in range(4)],
               "state": {"orientation": [0.0, 0.0, 0.0, 1.0]}}
        _integrate_local_space(local_map, {"raw": raw, "pose": [0.0, 0.0, 3.0]})
        self.assertEqual(local_map.frames_integrated, 1)
        self.assertEqual(local_map.last_camera_count, 4)
        self.assertGreater(local_map.last_down_clearance_m, 0.0)

    def test_local_sweep_ignores_single_hit_but_rejects_confirmed_occupancy(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=0.5, body_radius_m=0.5)
        start = [0.25, 0.25, 2.0]
        for column in range(-4, 7):
            for row in range(-4, 5):
                local_map.free_hits[(column, row)] = 1
        obstacle_cell = (2, 0)
        local_map.occupied_hits[obstacle_cell] = 1
        self.assertTrue(local_map.forward_sweep_clear(start, 0.0, 1.0, clearance_m=0.3))
        local_map.occupied_hits[obstacle_cell] = 2
        self.assertFalse(local_map.forward_sweep_clear(start, 0.0, 1.0, clearance_m=0.3))

    def test_local_sweep_applies_full_body_radius_plus_cell_quantization(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=0.5, body_radius_m=0.65)
        start = [0.25, 0.25, 2.0]
        # One metre from the swept centreline: outside the old reduced radius,
        # but inside the body radius plus half a grid-cell diagonal.
        local_map.occupied_hits[(1, 2)] = 2
        self.assertFalse(local_map.forward_sweep_clear(
            start, 0.0, 0.5, clearance_m=0.65
        ))

    def test_single_camera_observations_enable_local_swept_volume_guard(self):
        self.assertFalse(_sweep_guard_enabled(0))
        self.assertTrue(_sweep_guard_enabled(1))

    def test_move_outcomes_keep_no_progress_and_blocks_distinct(self):
        self.assertEqual(_move_failure_reason(displacement_m=0.0), "no_progress")
        self.assertEqual(_move_failure_reason(displacement_m=0.3), "escape_progress")
        self.assertEqual(_move_failure_reason(blocked_reasons=["local_sweep_blocked"]),
                         "swept_volume_blocked")
        self.assertEqual(_move_failure_reason(clearance_unknown=True),
                         "depth_unknown_or_insufficient")
        self.assertEqual(_move_failure_reason(plan_reason="no_connected_free_pose"),
                         "no_connected_route")

    def test_vertical_motion_override_applies_to_reposition_and_reacquisition(self):
        self.assertEqual(_bounded_vertical_moves(8, 0), 0)
        self.assertEqual(_bounded_vertical_moves(16, 2), 2)
        self.assertEqual(_bounded_vertical_moves(8, None), 8)

    def test_unresolved_route_uses_one_meter_cap_after_depth_and_sweep_checks(self):
        self.assertAlmostEqual(
            _reobserved_motion_cap(1.5, local_corridor=False,
                                   multiview_observation=True),
            1.0,
        )
        self.assertAlmostEqual(
            _reobserved_motion_cap(0.5, local_corridor=True,
                                   multiview_observation=True),
            0.5,
        )

    def test_exploration_step_cap_uses_one_meter_budget(self):
        self.assertEqual(
            _forward_step_cap("explore_region", None,
                              confirm_max_step_m=1.0, weak_confirm_max_step_m=0.5),
            (1.0, "exploration_cap"),
        )

    def test_local_corridor_clearance_uses_most_restrictive_direction(self):
        self.assertEqual(
            _directional_clearance({"left": 2.0, "center": 5.0, "right": 3.0}),
            2.0,
        )
        self.assertIsNone(
            _directional_clearance({"left": 2.0, "center": 5.0, "right": None})
        )

    def test_side_clearance_uses_left_and_right_camera_depths(self):
        raw = {"depth": [
            np.full((32, 32), 5.0, dtype=np.float32),
            np.full((32, 32), 4.0, dtype=np.float32),
            np.full((32, 32), 6.0, dtype=np.float32),
        ]}
        profile = _side_clearance_profile_m(raw)
        self.assertGreater(profile["left"], 3.5)
        self.assertLess(profile["left"], 4.55)
        self.assertGreater(profile["right"], 5.0)
        self.assertLess(profile["right"], 6.55)

    def test_lateral_escape_uses_clear_side_toward_grounded_waypoint(self):
        choice = _lateral_escape_choice(
            0.0, [0.0, -5.0], {"left": 4.0, "right": 9.0},
            requested_step_m=0.8, reserve_m=1.25,
        )
        self.assertEqual(choice["action"], "left")
        self.assertAlmostEqual(choice["step_m"], 0.8)
        self.assertAlmostEqual(choice["waypoint_alignment"], 1.0)

    def test_lateral_escape_rejects_sides_below_reserve(self):
        self.assertIsNone(_lateral_escape_choice(
            0.0, [0.0, 5.0], {"left": 1.2, "right": 1.1},
            requested_step_m=0.8, reserve_m=1.25,
        ))
    def test_lateral_escape_rejects_sideways_viewpoint_change_away_from_waypoint(self):
        self.assertIsNone(_lateral_escape_choice(
            0.0, [5.0, 0.0], {"left": 4.0, "right": 4.0},
            requested_step_m=0.8, reserve_m=1.25,
        ))

    def test_lateral_escape_uses_independent_body_clearance_reserve(self):
        choice = _lateral_escape_choice(
            0.0, [0.0, -5.0], {"left": 1.3, "right": 0.6},
            requested_step_m=0.8, reserve_m=0.75,
        )
        self.assertIsNotNone(choice)
        self.assertEqual(choice["action"], "left")
        self.assertAlmostEqual(choice["step_m"], 0.55)

    def test_lateral_directions_match_actual_ned_simulator_actions(self):
        for yaw in (0.0, 0.7, -2.0):
            for action, sign in (("left", -1), ("right", 1)):
                # AerialDojo next_pose_from_action uses +/- the yaw+90 vector.
                dx = sign * math.cos(yaw + math.pi / 2)
                dy = sign * math.sin(yaw + math.pi / 2)
                choice = _lateral_escape_choice(
                    yaw, [dx * 5, dy * 5], {"left": 4., "right": 4.},
                    requested_step_m=.5, reserve_m=1.25,
                )
                self.assertEqual(choice["action"], action)
                self.assertAlmostEqual(math.cos(choice["side_yaw_rad"]), dx)
                self.assertAlmostEqual(math.sin(choice["side_yaw_rad"]), dy)

    def test_bounded_lateral_detour_can_leave_blocked_forward_heading(self):
        choice = _lateral_escape_choice(
            0., [5., 0.], {"left": 4., "right": .5},
            requested_step_m=.5, reserve_m=1.25, allow_detour=True,
        )
        self.assertEqual(choice["action"], "left")
        self.assertLessEqual(choice["step_m"], .5)
        self.assertIsNone(_lateral_escape_choice(
            0., [0., 5.], {"left": 4., "right": .5},
            requested_step_m=.5, reserve_m=1.25, allow_detour=True,
        ))

    def test_successful_escape_does_not_blacklist_region_for_original_block(self):
        self.assertEqual(_move_failure_reason(
            displacement_m=.4, blocked_reasons=["local_sweep_blocked"],
        ), "escape_progress")
        self.assertEqual(_move_failure_reason(
            collision=True, displacement_m=.4,
        ), "collision")

    def test_fresh_surface_cannot_be_erased_by_old_free_ray_counts(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap()
        local_map.free_hits[(2, 0)] = 1000
        local_map.occupied_hits[(2, 0)] = 2
        local_map.recent_occupied_hits[(2, 0)] = 2
        self.assertTrue(local_map._occupied((2, 0)))
        self.assertFalse(local_map.forward_sweep_clear(
            [.25, .25, 2.], 0., 1., clearance_m=.65,
        ))
        local_map.reset()
        self.assertFalse(local_map.recent_occupied_hits)

    def test_astar_rejects_diagonal_corner_cutting(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=1., body_radius_m=.1)
        local_map.free_hits[(0, 0)] = 1
        local_map.free_hits[(1, 1)] = 1
        self.assertIsNone(local_map._astar((0, 0), (1, 1)))

    def test_route_inflation_matches_execution_capsule(self):
        from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
        local_map = LocalFreeSpaceMap(resolution_m=.5, body_radius_m=.65)
        local_map.free_hits[(1, 0)] = 1
        local_map.occupied_hits[(1, 2)] = 2
        self.assertFalse(local_map.is_traversable((1, 0)))

    def test_lookahead_preserves_route_bend_instead_of_cutting_corner(self):
        class Map:
            def forward_sweep_clear(self, start, yaw, distance, **kwargs):
                return abs(yaw) < .01
        point = _safe_route_lookahead(
            Map(), [0.,0.,2.], [[.5,0.,2.],[.5,.5,2.],[.5,1.,2.]], 2., .65,
        )
        self.assertEqual(point, [.5,0.,2.])

    def test_lookahead_rejects_blocked_first_segment(self):
        class Map:
            def forward_sweep_clear(self, *args, **kwargs):
                return False
        self.assertIsNone(_safe_route_lookahead(
            Map(), [0.,0.,2.], [[1.,0.,2.]], 1., .65,
        ))

    def test_missing_front_camera_does_not_shift_side_camera_indices(self):
        class RecordingMap:
            def integrate(self, images, pose, yaw, **kwargs):
                self.images = images
        local_map = RecordingMap()
        _integrate_local_space(local_map, {
            "pose": [0., 0., 2.],
            "raw": {"depth": [None, np.full((32,32), 5.)],
                    "state": {"orientation": [0.,0.,0.,1.]}},
        })
        self.assertIsNone(local_map.images[0])
        self.assertEqual(len(local_map.images), 2)

    def test_weak_candidate_can_be_approached_without_authorizing_confirmation(self):
        memory = GlobalMapMemory()
        memory.mark_scan_complete()
        graph = graph_with(confidence=.35)
        graph["nodes"][0]["observations"] = 1
        captured = []

        def filter_regions(regions, pose):
            captured.extend(regions)
            return [r for r in regions if r["region_id"].startswith("approach_")
                    and not r.get("blocked")]

        agent = ConceptGraphPSNAgent(memory, SkillLibrary(), HeuristicPlanner())
        decision, view = agent.decide(graph, [0,0,2], "find tree",
                                      region_filter=filter_regions)
        self.assertFalse(view.target_candidates[0]["confirmation_ready"])
        self.assertEqual(decision.skill, "explore_region")
        self.assertEqual(decision.region_id, "approach_node_1")
        self.assertTrue(any(r["region_id"] == "approach_node_1" for r in captured))
        memory.blocked_regions["approach_node_1"] = "no_progress"
        next_decision, _ = agent.decide(graph, [0,0,2], "find tree",
                                        region_filter=filter_regions)
        self.assertNotEqual(next_decision.skill, "confirm_target")
        self.assertNotEqual(next_decision.region_id, "approach_node_1")

    def test_angled_heading_candidates_stay_near_waypoint_and_within_turn_bound(self):
        candidates = _angled_heading_candidates(math.pi / 2.0, [0.0, 5.0])
        self.assertEqual([item["offset_degrees"] for item in candidates],
                         [25.0, -25.0, 40.0, -40.0])
        self.assertTrue(all(item["waypoint_alignment"] > 0.75 for item in candidates))
        self.assertTrue(all(abs(item["turn_degrees"]) <= 90.0 for item in candidates))

    def test_angled_heading_candidates_reject_zero_waypoint_and_extreme_offsets(self):
        self.assertEqual(_angled_heading_candidates(0.0, [0.0, 0.0]), [])
        self.assertEqual(_angled_heading_candidates(
            0.0, [1.0, 0.0], offsets_deg=(75.0, -90.0)
        ), [])

    def test_multiview_camera_extrinsics_match_body_frame_layout(self):
        front_rotation, front_translation = _camera_extrinsics(0)
        left_rotation, left_translation = _camera_extrinsics(1)
        right_rotation, right_translation = _camera_extrinsics(2)
        down_rotation, down_translation = _camera_extrinsics(3)
        np.testing.assert_allclose(front_rotation, np.eye(3), atol=1e-6)
        np.testing.assert_allclose(front_translation, [0.55, 0.0, 0.08], atol=1e-6)
        np.testing.assert_allclose(left_translation, [0.0, -0.55, 0.08], atol=1e-6)
        np.testing.assert_allclose(right_translation, [0.0, 0.55, 0.08], atol=1e-6)
        np.testing.assert_allclose(down_rotation[:, 0], [0.0, 0.0, 1.0], atol=1e-6)
        np.testing.assert_allclose(down_translation, [0.0, 0.0, 0.0], atol=1e-6)

    def test_initial_scan_then_exploration_and_target_confirmation(self):
        memory, skills = GlobalMapMemory(cell_size_m=30), SkillLibrary()
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        first, _ = agent.decide(graph_with(), [0, 0, 2], "find bus stop")
        self.assertEqual(first.skill, "initial_scan")
        agent.record_outcome(first, success=True)
        second, _ = agent.decide(graph_with(), [0, 0, 2], "find bus stop")
        self.assertEqual(second.skill, "explore_region")
        target_graph = graph_with("bus stop")
        third, _ = agent.decide(target_graph, [0, 0, 2], "find bus stop")
        self.assertEqual(third.skill, "confirm_target")
        self.assertEqual(third.target_id, "node_1")
        self.assertEqual(third.target_position, [10.0, 0.0, 2.0])
        agent.record_outcome(third, success=True)
        fourth, _ = agent.decide(target_graph, [10, 0, 2], "find bus stop")
        self.assertEqual(fourth.skill, "explore_region")

    def test_target_selection_mode_asks_llm_to_rank_reachable_regions_without_targets(self):
        calls = []
        def request(payload):
            calls.append(payload)
            return json.dumps({"skill": "explore_region", "target_id": None,
                               "region_id": payload["allowed_region_ids"][0],
                               "reason": "best exploration direction for the task"})

        planner = SceneGraphTargetPlanner(request)
        memory, skills = GlobalMapMemory(cell_size_m=5), SkillLibrary()
        agent = ConceptGraphPSNAgent(memory, skills, planner)
        graph = graph_with("tree")
        first, _ = agent.decide(graph, [0, 0, 2], "find window")
        self.assertEqual(first.skill, "initial_scan")
        self.assertEqual(calls, [])
        agent.record_outcome(first, success=True)
        second, _ = agent.decide(graph, [0, 0, 2], "find window")
        self.assertEqual(second.skill, "explore_region")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["kind"], "conceptgraph_exploration_selection")
        self.assertEqual(calls[0]["reachable_regions"][0]["id"], second.region_id)
        self.assertIn(second.region_id, calls[0]["allowed_region_ids"])

    def test_unknown_space_probe_is_bounded_by_fresh_directional_depth(self):
        self.assertEqual(_bounded_unknown_probe_step(1.0, 0.8), 0.25)
        self.assertEqual(_bounded_unknown_probe_step(0.1, 0.8), 0.1)
        self.assertEqual(_bounded_unknown_probe_step(0.5, 0.1), 0.1)
        self.assertEqual(_bounded_unknown_probe_step(0.5, 0.0), 0.0)

    def test_semantic_confirmation_stays_active_until_task_success(self):
        memory, skills = GlobalMapMemory(cell_size_m=30), SkillLibrary()
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        first, _ = agent.decide(graph_with(), [0, 0, 2], "find bus stop")
        agent.record_outcome(first, success=True)
        target_graph = graph_with("bus stop")
        decision, _ = agent.decide(target_graph, [0, 0, 2], "find bus stop")
        self.assertEqual(decision.skill, "confirm_target")
        agent.record_outcome(decision, success=True, task_success=False)
        follow_up, _ = agent.decide(target_graph, [0, 0, 2], "find bus stop")
        self.assertEqual(follow_up.skill, "confirm_target")
        self.assertEqual(follow_up.target_id, decision.target_id)
        agent.record_outcome(follow_up, success=True, task_success=True)
        self.assertIsNone(memory.active_target_id)

    def test_unreached_target_does_not_consume_confirmation_attempt(self):
        memory, skills = GlobalMapMemory(cell_size_m=30), SkillLibrary()
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        scan, _ = agent.decide(graph_with(), [0, 0, 2], "find bus stop")
        agent.record_outcome(scan, success=True)
        target_graph = graph_with("bus stop")
        decision, _ = agent.decide(target_graph, [0, 0, 2], "find bus stop")
        agent.record_outcome(
            decision, success=False, task_success=False, confirmation_attempted=False,
        )
        self.assertEqual(memory.target_attempts.get(decision.target_id, 0), 0)
        self.assertEqual(memory.active_target_id, decision.target_id)
        follow_up, _ = agent.decide(target_graph, [0, 0, 2], "find bus stop")
        self.assertEqual(follow_up.skill, "confirm_target")
        self.assertEqual(follow_up.target_id, decision.target_id)

    def test_repeated_unreached_target_is_bounded_without_counting_confirmation(self):
        memory, skills = GlobalMapMemory(cell_size_m=30), SkillLibrary()
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        scan, _ = agent.decide(graph_with(), [0, 0, 2], "find bus stop")
        agent.record_outcome(scan, success=True)
        graph = graph_with("bus stop")
        decision, _ = agent.decide(graph, [0, 0, 2], "find bus stop")
        for _ in range(6):
            agent.record_outcome(
                decision, success=False, task_success=False,
                confirmation_attempted=False,
            )
        self.assertEqual(memory.target_attempts.get(decision.target_id, 0), 0)
        self.assertEqual(memory.blocked_targets[decision.target_id], "repeated_unreached_navigation")
        self.assertIsNone(memory.active_target_id)
        follow_up, view = agent.decide(graph, [0, 0, 2], "find bus stop")
        self.assertNotEqual(follow_up.skill, "confirm_target")
        self.assertFalse(view.target_candidates)

    def test_llm_planner_cannot_invent_target_or_region_ids(self):
        view = GlobalMapMemory().view(graph_with("bus stop"), [0, 0, 2], "find bus stop")
        planner = JsonLLMPlanner(lambda _payload: '{"skill":"confirm_target","target_id":"invented"}')
        with self.assertRaisesRegex(ValueError, "not in the observed"):
            planner.choose("find bus stop", view)

    def test_single_view_low_confidence_target_is_kept_for_audit_but_not_confirmation(self):
        memory = GlobalMapMemory()
        graph = {"nodes": [{
            "node_id": "weak", "label": "cloth", "centroid": [2, 0, 2],
            "confidence": 0.3, "observations": 1,
        }]}
        view = memory.view(graph, [0, 0, 2], "find cloth")
        self.assertEqual([item["node_id"] for item in view.target_candidates], ["weak"])
        self.assertFalse(view.target_candidates[0]["confirmation_ready"])
        memory.mark_scan_complete()
        view = memory.view(graph, [0, 0, 2], "find cloth")
        choice = HeuristicPlanner().choose("find cloth", view)
        self.assertNotEqual(choice["skill"], "confirm_target")

    def test_high_confidence_single_view_target_remains_confirmable(self):
        memory = GlobalMapMemory(single_view_confirmation_confidence=0.5)
        graph = {"nodes": [{
            "node_id": "strong", "label": "sign", "centroid": [2, 0, 2],
            "confidence": 0.8, "observations": 1,
        }]}
        view = memory.view(graph, [0, 0, 2], "find sign")
        self.assertTrue(view.target_candidates[0]["confirmation_ready"])
        memory.mark_scan_complete()
        view = memory.view(graph, [0, 0, 2], "find sign")
        choice = HeuristicPlanner().choose("find sign", view)
        self.assertEqual(choice["skill"], "confirm_target")

    def test_skill_mutation_is_bounded_and_requires_separate_acceptance(self):
        skills = SkillLibrary()
        skill = skills.get("initial_scan")
        for _ in range(4):
            skills.record("initial_scan", success=True, reward=1.0)
        mutation = skills.evolve("initial_scan")
        self.assertTrue(mutation["pending"])
        self.assertNotEqual(mutation["old_value"], mutation["proposed_value"])
        self.assertFalse(skills.accept_mutation("initial_scan", mutation, evaluation_reward=0.5))
        self.assertEqual(skill.version, 1)
        self.assertTrue(skills.accept_mutation("initial_scan", mutation, evaluation_reward=1.1))
        self.assertEqual(skill.version, 2)

    def test_navigation_skills_publish_executor_action_sequences(self):
        skills = SkillLibrary()
        self.assertNotIn("direct_action", skills.skills)
        self.assertEqual(skills.get("confirm_target").action_sequence[0]["op"], "navigate_to")
        self.assertEqual(skills.get("confirm_target").action_sequence[-1]["op"],
                         "verify_target_evidence")
        self.assertTrue(skills.get("explore_region").action_sequence[0]["observe_after_each_action"])
        planner = JsonLLMPlanner(lambda _payload: '{"skill":"reobserve_scan"}')
        self.assertEqual({item["name"] for item in planner.skill_catalog}, set(skills.skills))

    def test_global_graph_inspection_is_an_explicit_two_turn_skill(self):
        requests = []
        responses = iter([
            '{"skill":"inspect_global_graph","target_id":null,"region_id":null}',
            '{"skill":"reobserve_scan","target_id":null,"region_id":null}',
        ])

        def request(payload):
            requests.append(dict(payload))
            return next(responses)

        planner = JsonLLMPlanner(request)
        view = GlobalMapMemory().view(graph_with("chair"), [0, 0, 2], "find chair")
        first = planner.choose("find chair", view)
        self.assertEqual(first["skill"], "inspect_global_graph")
        self.assertTrue(planner.last_diagnostics["global_graph_requested"])
        self.assertIn("inspect_global_graph", requests[0]["allowed_skills"])
        second = planner.choose("find chair", view)
        self.assertEqual(second["skill"], "reobserve_scan")
        self.assertIn("tool_result", requests[1])
        self.assertIn("map", requests[1])
        self.assertNotIn("inspect_global_graph", requests[1]["allowed_skills"])
        self.assertIn("graph_stats", requests[1]["map"])
        self.assertNotIn("metadata", requests[1]["map"]["objects"][0])

    def test_inspected_graph_uses_current_heading_and_up_positive_height(self):
        requests = []
        responses = iter(['{"skill":"inspect_global_graph"}', '{"skill":"reobserve_scan"}'])
        planner = JsonLLMPlanner(lambda payload: (requests.append(payload) or next(responses)),
                                 egocentric_graph=True)
        graph = graph_with("chair")
        graph["nodes"][0]["centroid"] = [8., 8., -2.]
        view = GlobalMapMemory().view(graph, [5., 4., 0.], "find chair")
        view.regions[0]["waypoint"] = [4., 2., 1.]
        planner.set_observation({"state": {"orientation": [0, 0, 0, 1]}})
        planner.choose("find chair", view)
        planner.set_observation({"state": {"orientation": [0, 0, math.sqrt(.5), math.sqrt(.5)]}})
        planner.choose("find chair", view)

        self.assertNotIn("map", requests[0])
        self.assertEqual(requests[0]["navigation_options"], requests[1]["navigation_options"])
        summary = requests[1]["map"]
        self.assertEqual(summary["objects"][0]["id"], "node_1")
        self.assertEqual(summary["objects"][0]["relative_location"], {
            "forward_m": 4., "right_m": -3., "up_m": 2., "bearing_deg": -36.9,
            "horizontal_distance_m": 5., "distance_3d_m": 5.39,
        })
        waypoint = summary["regions"][0]["relative_location"]
        self.assertEqual((waypoint["forward_m"], waypoint["right_m"], waypoint["up_m"]), (-2., 1., -1.))
        self.assertEqual(view.regions[0]["waypoint"], [4., 2., 1.])
        self.assertIn("navigation_map", requests[1])
        self.assertEqual(planner.last_diagnostics["graph_spatial_frame"], "uav_heading")

    def test_inspected_graph_falls_back_to_world_frame_without_heading(self):
        requests = []
        responses = iter(['{"skill":"inspect_global_graph"}', '{"skill":"reobserve_scan"}'])
        planner = JsonLLMPlanner(lambda payload: (requests.append(payload) or next(responses)),
                                 egocentric_graph=True)
        view = GlobalMapMemory().view(graph_with("chair"), [0, 0, 2], "find chair")
        planner.set_observation({"state": {"orientation": [0, 0, 0, 0]}})
        planner.choose("find chair", view)
        planner.choose("find chair", view)
        self.assertEqual(requests[1]["map"]["objects"][0]["position_m"], [10., 0., 2.])
        self.assertNotIn("spatial_frame", requests[1]["map"])
        self.assertEqual(planner.last_diagnostics["graph_spatial_frame"], "world_missing_heading")

    def test_graph_followup_rejects_repeated_inspection_and_keeps_summary_bounded(self):
        nodes = [
            {"node_id": f"node_{index}", "label": "object",
             "caption": "x" * 500, "centroid": [float(index), 0.0, 1.0],
             "metadata": {"viewpoint_history": ["history"] * 100}}
            for index in range(120)
        ]
        graph = {"nodes": nodes, "edges": [
            {"source": f"node_{index}", "target": f"node_{index + 1}",
             "relation": "near", "distance_m": 1.0}
            for index in range(119)
        ]}
        requests = []
        responses = iter([
            '{"skill":"inspect_global_graph"}',
            '{"skill":"inspect_global_graph"}',
            '{"skill":"reobserve_scan"}',
        ])

        def request(payload):
            requests.append(payload)
            return next(responses)

        planner = RetryingPlanner(JsonLLMPlanner(request), retry_backoff_s=0,
                                  max_attempts=3)
        view = GlobalMapMemory().view(graph, [0, 0, 2], "find object")
        self.assertEqual(planner.choose("find object", view)["skill"],
                         "inspect_global_graph")
        result = planner.choose("find object", view)
        self.assertEqual(result["skill"], "reobserve_scan")
        self.assertEqual(len(requests[1]["map"]["objects"]), 40)
        self.assertLess(len(json.dumps(requests[1]["map"])), 30000)
        self.assertEqual(requests[1]["map"]["graph_stats"]["total_nodes"], 120)
        self.assertNotIn("inspect_global_graph", requests[1]["allowed_skills"])
        self.assertNotIn("inspect_global_graph", requests[2]["allowed_skills"])

    def test_graph_inspection_has_action_cooldown_and_changed_context_gate(self):
        requests = []
        responses = iter([
            '{"skill":"inspect_global_graph"}',
            '{"skill":"reobserve_scan"}',
            '{"skill":"reobserve_scan"}',
            '{"skill":"inspect_global_graph"}',
            '{"skill":"reobserve_scan"}',
        ])

        def request(payload):
            requests.append(payload)
            return next(responses)

        planner = JsonLLMPlanner(request, graph_cooldown_actions=3)
        memory = GlobalMapMemory()
        view = memory.view(graph_with("chair"), [0, 0, 2], "find chair")
        self.assertEqual(planner.choose("find chair", view)["skill"],
                         "inspect_global_graph")
        self.assertEqual(planner.choose("find chair", view)["skill"], "reobserve_scan")
        self.assertEqual(planner.choose("find chair", view)["skill"], "reobserve_scan")
        self.assertNotIn("inspect_global_graph", requests[2]["allowed_skills"])
        self.assertFalse(requests[2]["graph_inspection"]["available"])

        for _ in range(3):
            memory.record_motion_feedback(action="forward", progress_m=1.0, reward=0.1)
        changed = memory.view({"nodes": [
            {**graph_with("chair")["nodes"][0], "node_id": "node_2",
             "centroid": [11.0, 0.0, 2.0]},
        ], "edges": []}, [0, 0, 2], "find chair")
        self.assertEqual(planner.choose("find chair", changed)["skill"],
                         "inspect_global_graph")
        self.assertTrue(requests[3]["graph_inspection"]["available"])

    def test_waypoint_geometry_respects_shortest_turn_and_standoff(self):
        yaw = yaw_from_quaternion_xyzw([0, 0, 0, 1])
        self.assertAlmostEqual(yaw, 0.0)
        self.assertEqual(turn_toward(yaw, 0, 1), ("rotr", 90.0))
        self.assertIsNone(turn_toward(yaw, 1, 0))
        self.assertAlmostEqual(bounded_translation(10, 4, 1), 1)
        self.assertAlmostEqual(bounded_translation(4.5, 4, 1), 0.5)
        self.assertAlmostEqual(bounded_translation(3, 4, 1), 0.0)

    def test_confirm_skill_exposes_vertical_gap_safety_bound(self):
        skill = SkillLibrary().get("confirm_target")
        self.assertEqual(skill.parameters["max_vertical_gap_m"], 2.5)
        self.assertLess(skill.min_parameters["max_vertical_gap_m"], 2.5)

    def test_failed_region_skill_does_not_consume_visit_budget(self):
        memory, skills = GlobalMapMemory(cell_size_m=5), SkillLibrary()
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        graph = graph_with()
        decision, _ = agent.decide(graph, [0, 0, 2], "find bus stop")
        agent.record_outcome(decision, success=True)
        decision, _ = agent.decide(graph, [0, 0, 2], "find chair")
        self.assertEqual(decision.skill, "explore_region")
        agent.record_outcome(decision, success=False, collision=True)
        self.assertEqual(memory.visited_regions, {})

    def test_repeated_or_collision_region_failures_are_blocked(self):
        memory, skills = GlobalMapMemory(cell_size_m=5), SkillLibrary()
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        graph = graph_with()
        decision, _ = agent.decide(graph, [0, 0, 2], "find bus stop")
        agent.record_outcome(decision, success=True)
        decision, view = agent.decide(graph, [0, 0, 2], "find chair")
        region_id = decision.region_id
        self.assertIsNotNone(region_id)
        agent.record_outcome(decision, success=False)
        self.assertNotIn(region_id, memory.blocked_regions)
        agent.record_outcome(decision, success=False)
        self.assertEqual(memory.blocked_regions[region_id], "repeated_execution_failure")
        self.assertTrue(all(r["region_id"] != region_id or r["blocked"] for r in memory.view(graph, [0, 0, 2], "find chair").regions))

    def test_region_failure_reason_is_retained_for_audit(self):
        memory = GlobalMapMemory()
        memory.record_region_failure("region_0_0", reason="no_progress")
        self.assertEqual(memory.region_failure_reasons["region_0_0"], {"no_progress": 1})
        self.assertEqual(memory.blocked_regions["region_0_0"], "no_progress")

    def test_region_safety_failure_blocks_route_for_episode(self):
        for reason in (
            "depth_unknown_or_insufficient", "no_connected_route", "no_progress",
            "swept_volume_blocked", "vertical_clearance_blocked",
        ):
            with self.subTest(reason=reason):
                memory = GlobalMapMemory()
                memory.record_region_failure("region_0_0", reason=reason)
                self.assertEqual(memory.blocked_regions["region_0_0"], reason)
                self.assertEqual(memory.region_failures["region_0_0"], 1)

    def test_far_regions_are_kept_for_audit_but_not_planning(self):
        memory, skills = GlobalMapMemory(cell_size_m=5, max_exploration_distance_m=5), SkillLibrary()
        graph = {"nodes": [{
            "node_id": "near", "label": "tree", "centroid": [2, 0, 2],
            "confidence": 0.8, "observations": 2,
        }, {
            "node_id": "far", "label": "tree", "centroid": [20, 0, 2],
            "confidence": 0.8, "observations": 2,
        }]}
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        first, _ = agent.decide(graph, [0, 0, 2], "find chair")
        agent.record_outcome(first, success=True)
        decision, view = agent.decide(graph, [0, 0, 2], "find chair")
        self.assertEqual(decision.region_id, "region_0_0")
        far = next(r for r in view.regions if r["region_id"] == "region_4_0")
        self.assertFalse(far["distance_eligible"])

    def test_far_target_nodes_are_not_executable_candidates(self):
        memory = GlobalMapMemory(max_exploration_distance_m=15)
        graph = {"nodes": [{
            "node_id": "far_target", "label": "bus stop", "centroid": [20, 0, 2],
            "confidence": 0.9, "observations": 3,
        }]}
        view = memory.view(graph, [0, 0, 2], "find bus stop")
        self.assertEqual(view.target_candidates, [])

    def test_extended_base_task_distance_can_be_enabled_explicitly(self):
        memory = GlobalMapMemory(max_exploration_distance_m=30)
        graph = {"nodes": [{
            "node_id": "far_target", "label": "bus stop", "centroid": [20, 0, 2],
            "confidence": 0.9, "observations": 3,
        }]}
        view = memory.view(graph, [0, 0, 2], "find bus stop")
        self.assertEqual([item["node_id"] for item in view.target_candidates], ["far_target"])

    def test_region_waypoint_stays_one_and_a_half_metres_from_object_anchor(self):
        memory = GlobalMapMemory(cell_size_m=30)
        view = memory.view(graph_with(), [0, 0, 2], "find chair")
        waypoint = view.regions[0]["waypoint"]
        self.assertAlmostEqual(waypoint[0], 8.5)
        self.assertAlmostEqual(waypoint[1], 0.0)

    def test_target_synonyms_ground_observed_candidate(self):
        memory = GlobalMapMemory()
        graph = {"nodes": [{
            "node_id": "cloth_1", "label": "cloth", "caption": "striped hanging cover",
            "centroid": [2, 0, 2], "confidence": 0.8, "observations": 2,
        }]}
        view = memory.view(graph, [0, 0, 2], "find a rectangular textile decoration")
        self.assertEqual([item["node_id"] for item in view.target_candidates], ["cloth_1"])

    def test_fantasycity_task_language_matches_detector_category_labels(self):
        cases = [
            ("log pile", "Several short gray-brown logs are layered on a wooden rack"),
            ("vase", "A white glazed jug with blue floral decoration"),
            ("bush", "A dense rounded green shrub with bright red flowers"),
            ("potted plant", "A ceramic planter containing green leaves"),
        ]
        for label, description in cases:
            with self.subTest(label=label):
                self.assertTrue(_tokens(label) & _tokens(description))

    def test_target_candidates_are_found_for_plural_log_description(self):
        graph = {"nodes": [{
            "node_id": "logs", "label": "log pile", "caption": "wood logs",
            "centroid": [2, 0, 2], "confidence": 0.8, "observations": 2,
        }]}
        view = GlobalMapMemory().view(
            graph, [0, 0, 2], "Several short gray-brown logs are layered on a rack"
        )
        self.assertEqual([item["node_id"] for item in view.target_candidates], ["logs"])

    def test_task_language_aliases_ground_potted_plant_and_jug_basket(self):
        graph = {"nodes": [
            {"node_id": "pot_1", "label": "pot", "centroid": [2, 0, 2],
             "confidence": 0.8, "observations": 2},
            {"node_id": "jug_1", "label": "jug", "centroid": [3, 0, 2],
             "confidence": 0.8, "observations": 2},
        ]}
        pot_view = GlobalMapMemory().view(graph, [0, 0, 2], "potted plant in a ceramic planter")
        basket_view = GlobalMapMemory().view(graph, [0, 0, 2], "wicker basket for carrying goods")
        self.assertIn("pot_1", {item["node_id"] for item in pot_view.target_candidates})
        self.assertIn("jug_1", {item["node_id"] for item in basket_view.target_candidates})

    def test_geometrically_blocked_target_is_removed_from_planner_candidates(self):
        memory = GlobalMapMemory()
        graph = {"nodes": [{
            "node_id": "pot_1", "label": "pot", "caption": "planter",
            "centroid": [2, 0, 0], "confidence": 0.8, "observations": 2,
        }]}
        memory.block_target("pot_1", "vertical_gap_blocked")
        view = memory.view(graph, [0, 0, 5], "find planter")
        self.assertEqual(view.target_candidates, [])

    def test_invalid_llm_choice_falls_back_and_is_auditable(self):
        view = GlobalMapMemory().view(graph_with("chair"), [0, 0, 2], "find bus stop")
        primary = JsonLLMPlanner(lambda _payload: '{"skill":"confirm_target","target_id":"made_up"}')
        planner = FallbackPlanner(primary, HeuristicPlanner())
        choice = planner.choose("find bus stop", view)
        self.assertEqual(choice["skill"], "initial_scan")
        self.assertIn("fallback after ValueError", choice["reason"])
        self.assertEqual(planner.last_fallback_reason, "ValueError")
        self.assertEqual(planner.last_diagnostics["message"],
                         "planner selected a target that is not in the observed candidate set")
        self.assertEqual(planner.last_diagnostics["returned_target_id"], "made_up")

    def test_llm_diagnostics_capture_malformed_response_without_secrets(self):
        planner = JsonLLMPlanner(lambda _payload: "```json\n{bad}\n```")
        with self.assertRaisesRegex(ValueError, "JSON object"):
            planner.choose("find bus stop", GlobalMapMemory().view(graph_with(), [0, 0, 2], "find bus stop"))
        self.assertEqual(planner.last_diagnostics["stage"], "validation")
        self.assertIn("{bad}", planner.last_diagnostics["raw_preview"])

    def test_llm_accepts_fenced_json_and_exposes_compact_options(self):
        captured = {}
        def request(payload):
            captured.update(payload)
            return "```json\n{\"skill\":\"initial_scan\",\"target_id\":null,\"region_id\":null}\n```"
        planner = JsonLLMPlanner(request)
        view = GlobalMapMemory().view(graph_with(), [0, 0, 2], "find bus stop")
        choice = planner.choose("find bus stop", view)
        self.assertEqual(choice["skill"], "initial_scan")
        self.assertIn("allowed_region_ids", captured)
        self.assertNotIn("selection_options", captured)
        self.assertIn("targets", captured["map"])
        self.assertIn("regions", captured["map"])

    def test_front_clearance_returns_unknown_for_sparse_and_root_axis_for_clear(self):
        sparse = np.zeros((100, 100), dtype=np.float32)
        self.assertIsNone(_front_clearance_m({"depth": [sparse]}))
        clear = np.full((100, 100), 5.0, dtype=np.float32)
        clearance = _front_clearance_m({"depth": [clear]})
        self.assertGreater(clearance, 4.5)
        self.assertLess(clearance, 5.55)
        self.assertEqual(_front_clearance_profile_m({"depth": [clear]}),
                         {"left": clearance, "center": clearance, "right": clearance})
        self.assertAlmostEqual(_vertical_clearance_m({"depth": [clear]}), 5.0)

    def test_front_clearance_sees_edge_obstacle_in_projected_body_corridor(self):
        depth = np.full((100, 100), 5.0, dtype=np.float32)
        depth[20:80, 10:25] = 0.8
        self.assertLess(_front_clearance_m({"depth": [depth]}), 1.3)
        self.assertEqual(_clearance_limited_step(
            _front_clearance_m({"depth": [depth]}), .5, reserve_m=1.25), 0.)

    def test_vertical_clearance_requires_all_image_bands(self):
        depth = np.full((100, 100), 5.0, dtype=np.float32)
        depth[:35, 20:80] = 0.5
        self.assertLess(_vertical_clearance_m({"depth": [depth]}), 1.0)
        depth[65:95, 10:90] = 0.0
        self.assertIsNone(_vertical_clearance_m({"depth": [depth]}))

    def test_vertical_escape_prefers_the_clearer_direction(self):
        depth = np.full((32, 32), 2.0, dtype=np.float32)
        depth[:10, :] = 4.0
        depth[21:, :] = 1.2
        raw = {"depth": [depth]}
        profile = _vertical_clearance_profile_m(raw)
        self.assertGreater(profile["up"], profile["down"])
        choice = _vertical_escape_choice(raw, max_step_m=0.25, reserve_m=0.5)
        self.assertEqual(choice["action"], "ascend")
        self.assertAlmostEqual(choice["executed_step_m"], 0.25)

    def test_vertical_escape_rejects_unknown_clearance(self):
        depth = np.full((32, 32), np.nan, dtype=np.float32)
        self.assertIsNone(_vertical_escape_choice({"depth": [depth]}))

    def test_clearance_reserve_blocks_short_steps_that_leave_insufficient_margin(self):
        self.assertEqual(_clearance_limited_step(2.10, 0.5, reserve_m=2.25,
                                                 max_step_m=0.25), 0.0)
        self.assertEqual(_clearance_limited_step(1.64, 0.5, reserve_m=1.75,
                                                 max_step_m=0.25), 0.0)
        self.assertAlmostEqual(_clearance_limited_step(2.50, 0.5, reserve_m=2.25,
                                                       max_step_m=0.25), 0.25)

    def test_confirmation_accepts_new_stable_same_label_evidence(self):
        prior = {"node_id": "node_1", "label": "cloth", "centroid": [1, 2, 3], "observations": 3}
        candidates = [{"node_id": "node_9", "label": "cloth", "centroid": [1.5, 2, 3], "observations": 2}]
        evidence = _fresh_target_evidence(prior, candidates)
        self.assertTrue(evidence["found"])
        self.assertEqual(evidence["reason"], "nearby_stable_same_label_node")

    def test_confirmation_does_not_reuse_existing_same_label_node_as_new_evidence(self):
        prior = {"node_id": "node_1", "label": "cloth", "centroid": [1, 2, 3], "observations": 3}
        candidates = [{"node_id": "node_1", "label": "cloth", "centroid": [1, 2, 3], "observations": 3}]
        evidence = _fresh_target_evidence(prior, candidates, {"node_1"})
        self.assertFalse(evidence["found"])

    def test_confirmed_target_does_not_hide_other_grounded_candidates(self):
        memory, skills = GlobalMapMemory(), SkillLibrary()
        memory.confirmed_target_id = "node_1"
        memory.mark_scan_complete()
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        graph = {"nodes": [
            {"node_id": "node_1", "label": "bus stop", "centroid": [3, 0, 2],
             "confidence": 0.9, "observations": 3},
            {"node_id": "node_2", "label": "bus stop", "centroid": [5, 0, 2],
             "confidence": 0.8, "observations": 2},
        ]}
        decision, _ = agent.decide(graph, [0, 0, 2], "find bus stop")
        self.assertEqual(decision.skill, "confirm_target")
        self.assertEqual(decision.target_id, "node_2")

    def test_confirmed_target_followup_uses_planner_candidate_choice(self):
        class SelectFarCandidate:
            def choose(self, _task, view):
                self.visible_ids = [item["node_id"] for item in view.target_candidates]
                return {"skill": "confirm_target", "target_id": "far_high_confidence",
                        "region_id": None, "reason": "matches task appearance"}

        memory, skills = GlobalMapMemory(), SkillLibrary()
        memory.mark_scan_complete()
        memory.confirmed_target_id = "nearby_confirmed"
        graph = {"nodes": [
            {"node_id": "nearby_confirmed", "label": "cloth", "centroid": [1, 0, 2],
             "confidence": 0.4, "observations": 3},
            {"node_id": "far_high_confidence", "label": "cloth", "centroid": [9, 0, 2],
             "confidence": 0.9, "observations": 2},
            {"node_id": "near_low_confidence", "label": "cloth", "centroid": [2, 0, 2],
             "confidence": 0.3, "observations": 2},
        ]}
        planner = SelectFarCandidate()
        decision, _ = ConceptGraphPSNAgent(memory, skills, planner).decide(
            graph, [0, 0, 2], "find cloth"
        )
        self.assertEqual(decision.target_id, "far_high_confidence")
        self.assertEqual(planner.visible_ids,
                         ["far_high_confidence", "near_low_confidence"])

    def test_other_targets_confirmation_budget_does_not_hide_new_candidate(self):
        memory, skills = GlobalMapMemory(), SkillLibrary()
        memory.mark_scan_complete()
        memory.target_attempts = {"old_1": 1, "old_2": 1, "old_3": 1}
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        decision, _ = agent.decide(graph_with("bus stop"), [0, 0, 2], "find bus stop")
        self.assertEqual(decision.skill, "confirm_target")
        self.assertEqual(decision.target_id, "node_1")

    def test_skill_max_region_visits_controls_planner_candidates(self):
        class InspectRegions:
            def choose(self, _task, view):
                self.region_ids = [region["region_id"] for region in view.regions]
                return {"skill": "return_or_finish", "target_id": None,
                        "region_id": None, "reason": "test"}

        memory, skills = GlobalMapMemory(), SkillLibrary()
        memory.mark_scan_complete()
        memory.visited_regions["region_0_0"] = 2
        skills.get("explore_region").parameters["max_region_visits"] = 3
        planner = InspectRegions()
        graph = graph_with("tree")
        agent = ConceptGraphPSNAgent(memory, skills, planner)
        agent.decide(graph, [0, 0, 2], "find chair")
        self.assertIn("region_0_0", planner.region_ids)
        skills.get("explore_region").parameters["max_region_visits"] = 2
        agent.decide(graph, [0, 0, 2], "find chair")
        self.assertNotIn("region_0_0", planner.region_ids)

    def test_no_executable_map_options_trigger_only_bounded_reobservations(self):
        memory, skills = GlobalMapMemory(), SkillLibrary()
        memory.mark_scan_complete()
        memory.visited_regions = {"region_0_0": 2}
        agent = ConceptGraphPSNAgent(memory, skills, HeuristicPlanner())
        graph = graph_with("tree")

        first, _ = agent.decide(graph, [0, 0, 2], "find bus stop")
        self.assertEqual(first.skill, "reobserve_scan")
        agent.record_outcome(first, success=True)
        self.assertEqual(memory.reobserve_attempts, 1)

        second, _ = agent.decide(graph, [0, 0, 2], "find bus stop")
        self.assertEqual(second.skill, "reobserve_scan")
        agent.record_outcome(second, success=True)
        self.assertEqual(memory.reobserve_attempts, 2)

        final, _ = agent.decide(graph, [0, 0, 2], "find bus stop")
        self.assertEqual(final.skill, "return_or_finish")

    def test_reobserve_request_cannot_preempt_available_target(self):
        class PrematureRecoveryPlanner:
            def choose(self, _task, _view):
                return {"skill": "reobserve_scan", "target_id": None,
                        "region_id": None, "reason": "test"}

        memory = GlobalMapMemory()
        memory.mark_scan_complete()
        memory.reobserve_attempts = memory.max_reobservations
        graph = graph_with("bus stop")
        decision, _ = ConceptGraphPSNAgent(
            memory, SkillLibrary(), PrematureRecoveryPlanner()
        ).decide(graph, [0, 0, 2], "find bus stop")
        self.assertEqual(decision.skill, "confirm_target")

    def test_exhausted_reobserve_request_cannot_preempt_available_region(self):
        class PrematureRecoveryPlanner:
            def choose(self, _task, _view):
                return {"skill": "reobserve_scan", "target_id": None,
                        "region_id": None, "reason": "test"}

        memory = GlobalMapMemory(max_reobservations=0)
        memory.mark_scan_complete()
        decision, _ = ConceptGraphPSNAgent(
            memory, SkillLibrary(), PrematureRecoveryPlanner()
        ).decide(graph_with("tree"), [0, 0, 2], "find chair")
        self.assertEqual(decision.skill, "explore_region")
        self.assertEqual(decision.region_id, "region_0_0")

    def test_planner_can_choose_region_while_target_candidates_are_visible(self):
        class ExplorePlanner:
            def choose(self, _task, _view):
                return {"skill": "explore_region", "target_id": None,
                        "region_id": "region_0_0", "reason": "test"}

        memory, skills = GlobalMapMemory(), SkillLibrary()
        memory.mark_scan_complete()
        agent = ConceptGraphPSNAgent(memory, skills, ExplorePlanner())
        decision, _ = agent.decide(graph_with("bus stop"), [0, 0, 2], "find bus stop")
        self.assertEqual(decision.skill, "explore_region")
        self.assertEqual(decision.region_id, "region_0_0")

    def test_partial_exploration_keeps_active_region_without_recalling_planner(self):
        class CountingPlanner:
            def __init__(self):
                self.calls = 0

            def choose(self, _task, _view):
                self.calls += 1
                return {"skill": "explore_region", "target_id": None,
                        "region_id": "region_commit", "reason": "choose route"}

        memory, skills = GlobalMapMemory(), SkillLibrary()
        memory.mark_scan_complete()
        planner = CountingPlanner()
        agent = ConceptGraphPSNAgent(memory, skills, planner)
        region_filter = lambda _regions, _pose: [{
            "region_id": "region_commit", "waypoint": [5.0, 0.0, 2.0],
            "distance_m": 5.0, "distance_eligible": True, "blocked": False,
            "visit_count": 0,
        }]
        first, _ = agent.decide({"nodes": [], "edges": []}, [0.0, 0.0, 2.0],
                                "find chair", region_filter=region_filter)
        self.assertEqual(first.region_id, "region_commit")
        agent.record_outcome(first, success=False, failure_reason="partial_progress")

        second, _ = agent.decide({"nodes": [], "edges": []}, [1.0, 0.0, 2.0],
                                 "find chair", region_filter=region_filter)
        self.assertEqual(second.region_id, "region_commit")
        self.assertIn("continue the current", second.reason)
        self.assertEqual(planner.calls, 1)

        agent.record_outcome(second, success=True)
        self.assertIsNone(memory.active_region_id)

    def test_many_progressing_segments_neither_block_nor_visit_region(self):
        memory = GlobalMapMemory()
        memory.mark_scan_complete()
        agent = ConceptGraphPSNAgent(memory, SkillLibrary(), HeuristicPlanner())
        decision, _ = agent.decide(graph_with(), [0,0,2], "find bus stop")
        self.assertEqual(decision.skill, "explore_region")
        for _ in range(12):
            agent.record_outcome(decision, success=False, failure_reason="partial_progress")
        self.assertNotIn(decision.region_id, memory.blocked_regions)
        self.assertNotIn(decision.region_id, memory.visited_regions)
        self.assertNotIn(decision.region_id, memory.region_failures)

    def test_progressing_target_approach_does_not_exhaust_failure_budget(self):
        memory = GlobalMapMemory()
        memory.mark_scan_complete()
        agent = ConceptGraphPSNAgent(memory, SkillLibrary(), HeuristicPlanner())
        decision, _ = agent.decide(graph_with(), [0,0,2], "find tree")
        self.assertEqual(decision.skill, "confirm_target")
        for _ in range(12):
            agent.record_outcome(decision, success=False, task_success=False,
                                 confirmation_attempted=False,
                                 failure_reason="partial_progress")
        self.assertNotIn(decision.target_id, memory.blocked_targets)
        self.assertNotIn(decision.target_id, memory.target_attempts)
        self.assertNotIn(decision.target_id, memory.target_navigation_failures)
        self.assertEqual(memory.active_target_id, decision.target_id)

    def test_uncertain_target_keeps_independent_body_and_localization_standoff(self):
        self.assertAlmostEqual(_target_standoff(1.5, {'uncertainty_m': 1.287}, .65), 2.187)
        self.assertEqual(_target_standoff(1.5, {'uncertainty_m': .2}, .65), 1.5)
        # Raising uncertainty must never authorize a closer approach.
        distances = [_target_standoff(1.5, {'uncertainty_m': u}, .65)
                     for u in (0., .5, 1., 2.)]
        self.assertEqual(distances, sorted(distances))

    def test_disabled_vertical_reposition_retains_high_target_as_approach_lead(self):
        candidates = [{'node_id': 'n', 'centroid': [2.,0.,-5.], 'confirmation_ready': True}]
        fixed = _executable_target_options(candidates, [0.,0.,0.], vertical_moves=0)
        self.assertFalse(fixed[0]['confirmation_ready'])
        self.assertEqual(fixed[0]['node_id'], 'n')
        self.assertTrue(candidates[0]['confirmation_ready'])
        movable = _executable_target_options(candidates, [0.,0.,0.], vertical_moves=2)
        self.assertTrue(movable[0]['confirmation_ready'])

    def test_clearance_limited_step_uses_small_progress_steps(self):
        self.assertAlmostEqual(_clearance_limited_step(1.02, 0.5), 0.27)
        self.assertEqual(_clearance_limited_step(0.72, 0.5), 0.0)
        self.assertAlmostEqual(
            _clearance_limited_step(1.74, 0.5, reserve_m=0.75), 0.5
        )
        self.assertAlmostEqual(
            _clearance_limited_step(1.74, 0.5, reserve_m=1.25, max_step_m=0.25),
            0.25,
        )
        self.assertEqual(_clearance_limited_step(0.60, 0.5), 0.0)
        self.assertEqual(_clearance_limited_step(None, 0.5), 0.0)

    def test_confirmation_arrival_tolerance_covers_local_grid_quantization(self):
        self.assertAlmostEqual(_arrival_threshold("confirm_target", 1.5), 1.65)
        self.assertAlmostEqual(_arrival_threshold("explore_region", 0.75), 0.75)

    def test_single_view_low_confidence_target_uses_probe_step_cap(self):
        candidate = {"observations": 1, "confidence": 0.43}
        self.assertEqual(
            _forward_step_cap("confirm_target", candidate,
                              confirm_max_step_m=0.5, weak_confirm_max_step_m=0.25),
            (0.25, "single_view_low_confidence_candidate"),
        )
        stable = {"observations": 3, "confidence": 0.7}
        self.assertEqual(
            _forward_step_cap("confirm_target", stable,
                              confirm_max_step_m=0.5, weak_confirm_max_step_m=0.25),
            (0.5, None),
        )

    def test_grounding_audit_separates_map_candidates_from_semantic_confirmation(self):
        episode = {
            "task_id": "1",
            "decision_map_audit": [{"target_candidates": [
                {"node_id": "near", "label": "cloth", "centroid": [2, 0, 0]},
                {"node_id": "far", "label": "cloth", "centroid": [5, 0, 0]},
            ]}],
            "skill_outcomes": [{"success": True, "prior_candidate": {
                "node_id": "far", "label": "cloth", "centroid": [5, 0, 0],
            }}],
        }
        report = _grounding_audit([episode], {"1": [(0.0, 0.0, 0.0)]})
        self.assertEqual(report["episodes_with_candidate_within_success_radius"], 1)
        self.assertEqual(report["unique_candidate_nodes"], 2)
        self.assertEqual(report["selected_candidates_within_success_radius"], 0)
        self.assertEqual(report["confirmed_outside_success_radius"], 1)

    def test_pilot_summary_uses_episode_denominator_and_reports_outcomes(self):
        rows = [
            {"task_id": "1", "task_success": True, "oracle_success": True,
             "collision": False, "action_count": 10, "path_length_m": 2.0,
             "distance_to_goal": 0.0, "termination_reason": "success_radius"},
            {"task_id": "2", "task_success": False, "oracle_success": True,
             "collision": True, "action_count": 20, "path_length_m": 4.0,
             "distance_to_goal": 3.0, "termination_reason": "collision"},
        ]
        summary = _summarize(rows, budget=100, max_decisions=12)
        self.assertEqual(summary["task_success_rate"], 0.5)
        self.assertEqual(summary["oracle_success_rate"], 1.0)
        self.assertEqual(summary["collision_rate"], 0.5)
        self.assertEqual(summary["mean_action_count"], 15.0)
        self.assertEqual(summary["action_budget_per_episode"], 100)
        self.assertEqual(summary["max_decisions_per_episode"], 12)

    def test_pilot_labels_planner_finish_when_simulator_has_no_reason(self):
        result = {
            "simulator_feedback": {"termination_reason": ""},
            "decisions": [{"skill": "initial_scan"}, {"skill": "return_or_finish"}],
        }
        self.assertEqual(_termination_reason(result), "planner_finish")

    def test_pilot_resume_requires_exact_task_and_run_configuration(self):
        config = {"action_budget_per_episode": 100, "max_decisions": 12,
                  "explore_clearance_reserve_m": 2.25}
        result = {"task_id": "145", "run_configuration": dict(config)}
        self.assertTrue(_matches_run_configuration(result, "145", config))
        self.assertFalse(_matches_run_configuration(result, "145", {
            **config, "max_decisions": 16,
        }))
        self.assertFalse(_matches_run_configuration(result, "146", config))
        self.assertFalse(_matches_run_configuration({"task_id": "145"}, "145", config))

    def test_runner_failures_are_counted_separately_from_episode_outcomes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            infra_log = root / "infra.log"
            infra_log.write_text("ConnectionRefusedError: server unavailable")
            runner_log = root / "runner.log"
            runner_log.write_text("ValueError: invalid skill response")
            self.assertEqual(_classify_runner_failure(infra_log), "infrastructure")
            self.assertEqual(_classify_runner_failure(runner_log), "runner_error")

            error_path = root / "errors.jsonl"
            error_path.write_text("\n".join([
                json.dumps({"task_id": "4", "failure_category": "infrastructure"}),
                json.dumps({"task_id": "91", "failure_category": "runner_error"}),
                json.dumps({"task_id": "62"}),
            ]) + "\n")
            self.assertEqual(_failure_summary(error_path), {
                "failed_attempt_count": 3,
                "infrastructure_failure_attempt_count": 1,
                "runner_error_attempt_count": 1,
                "unclassified_failure_attempt_count": 1,
                "failed_attempt_task_ids": ["4", "91", "62"],
            })


if __name__ == "__main__":
    unittest.main()
