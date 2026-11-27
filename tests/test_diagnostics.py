import json
import math
import tempfile
import unittest
from pathlib import Path

from scripts.analyze_initial_heading import analyze_task
from scripts.analyze_uav_geometry import analyze_config, load_jsonc
from scripts.run_sim_smoke import _jsonable_collision_info


class UAVGeometryAnalysisTests(unittest.TestCase):
    def test_jsonc_comment_parser_preserves_comment_markers_in_strings(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.jsonc"
            path.write_text('{\n // heading\n "url": "https://example.test/a",\n "enabled": true\n}\n')
            self.assertEqual(load_jsonc(path), {
                "url": "https://example.test/a", "enabled": True,
            })

    def test_collision_mesh_bounds_exclude_visual_only_propellers(self):
        config = {
            "physics-type": "non-physics",
            "links": [
                {"name": "Frame", "collision": {"enabled": True},
                 "visual": {"geometry": {"name": "/Drone/Quadrotor1"}}},
                {"name": "Prop_FL", "visual": {"geometry": {"name": "/Drone/Propeller"}}},
            ],
            "joints": [{"id": "Frame_Prop_FL", "parent-link": "Frame",
                        "child-link": "Prop_FL", "origin": {"xyz": "0.253 -0.253 -0.01"}}],
        }
        report = analyze_config(config, configured_guard_radius_m=0.65, mesh_bounds={
            "/Drone/Quadrotor1": {"min": [-0.4, -0.3, -0.1], "max": [0.4, 0.3, 0.1]},
            "/Drone/Propeller": {"min": [-2, -2, -2], "max": [2, 2, 2]},
        })
        self.assertEqual(report["active_collision_links"], ["Frame"])
        self.assertEqual([row["asset"] for row in report["visual_mesh_bounds"]], ["/Drone/Quadrotor1"])
        self.assertAlmostEqual(report["attachment_envelope"]["horizontal_radius_m"], math.sqrt(2) * 0.253)
        self.assertAlmostEqual(report["planner_guard"]["recommended_horizontal_radius_m"], 0.65)

    def test_collision_info_keeps_object_and_hit_geometry(self):
        result = _jsonable_collision_info({
            "has_collided": True,
            "object_name": "potted plant",
            "penetration_depth": 0.12,
            "position": {"x_val": 1.0, "y_val": 2.0, "z_val": 3.0},
            "impact_point": [4.0, 5.0, 6.0],
            "normal": {"x": 0.0, "y": 1.0, "z": 0.0},
            "actor_path": "/Game/Level.Actor",
            "component_path": "/Game/Level.Actor.Component",
            "ignored_payload": object(),
        })
        self.assertEqual(result["object_name"], "potted plant")
        self.assertEqual(result["position"], [1.0, 2.0, 3.0])
        self.assertEqual(result["impact_point"], [4.0, 5.0, 6.0])
        self.assertNotIn("ignored_payload", result)
        self.assertEqual(result["actor_path"], "/Game/Level.Actor")
        self.assertEqual(result["component_path"], "/Game/Level.Actor.Component")


class InitialHeadingAnalysisTests(unittest.TestCase):
    @staticmethod
    def task(goal, *, start=(0.0, 0.0, 0.0), yaw_degrees=0.0, task_id="x"):
        yaw = math.radians(yaw_degrees)
        return {
            "episode_id": task_id,
            "category": "target",
            "start_pose": {
                "start_position": list(start),
                "start_quaternion_xyzw": [0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)],
            },
            "goal_pose": {"goal_position": list(goal)},
        }

    def test_fixed_heading_reaches_target_ahead_and_aligned(self):
        row = analyze_task(self.task((8.0, 1.0, 1.0)))
        self.assertTrue(row["enters_success_radius"])
        self.assertTrue(row["ideal_visual_upper_bound"])
        self.assertAlmostEqual(row["success_entry_distance_m"], 5.354249, places=5)

    def test_target_behind_is_not_reached_by_forward_ray(self):
        row = analyze_task(self.task((-4.0, 0.0, 0.0)))
        self.assertFalse(row["enters_success_radius"])
        self.assertFalse(row["ideal_visual_upper_bound"])

    def test_target_inside_initial_success_radius_counts_without_forward_motion(self):
        row = analyze_task(self.task((0.0, 2.0, 0.0)))
        self.assertTrue(row["enters_success_radius"])
        self.assertEqual(row["success_entry_distance_m"], 0.0)


if __name__ == "__main__":
    unittest.main()
