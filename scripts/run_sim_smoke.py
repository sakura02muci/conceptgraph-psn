#!/usr/bin/env python3
"""Run one ConceptGraph + skill-selection episode in AerialDojo.

The runner uses the ConceptGraph and PSN client and writes a compact audit log.
The LLM selects macro skills; the local executor runs their bounded action sequences.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cgpsn import (ConceptGraphPSNAgent, Decision, RetryingPlanner, GlobalMapMemory,
                   JsonLLMPlanner, SkillLibrary)  # noqa: E402
from cgpsn.diagnostics import save_collision_snapshot  # noqa: E402
from cgpsn.verification import VisualTargetVerifier  # noqa: E402
from cgpsn.progress import NavigationProgress, distance_xy, navigation_reward  # noqa: E402
from cgpsn.route_execution import exploration_standoff, grounded_descent, select_route_action
from cgpsn.active_navigation import ActiveExplorer, motion_evidence
from cgpsn.motion import bounded_translation, turn_toward, yaw_from_quaternion_xyzw  # noqa: E402
from cgpsn.depth_safety import projected_horizontal_clearance  # noqa: E402
from cgpsn.motion_safety import assess_horizontal_action, HORIZONTAL_OFFSETS  # noqa: E402
from cgpsn.target_views import (confirmation_turns, segment_outside_target,
                               select_confirmation_viewpoint)
from cgpsn.camera_rig import camera_offsets_body, horizontal_camera_parameters
from cgpsn.sim_options import add_simulation_options, validate_llm_visual_grounding
from cgpsn.navigation_skills import RecoveryMonitor, TargetAltitudeApproach, VerticalSearch
from cgpsn.llm_grounding import LLMVisualGrounder
from cgpsn.llm_confirmation import LiveTargetConfirmation
from cgpsn.skills import outcome_reward  # noqa: E402
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap  # noqa: E402
from conceptgraphs_uav.graph import ConceptGraphBuilder  # noqa: E402
from psn_uav.model_client import (ModelClientConfig, OpenAICompatibleClient,
                                  multimodal_content)  # noqa: E402
from cgpsn.task_io import load_task_file  # noqa: E402
try:
    from scripts.run_metadata import collect_run_provenance, sha256_file  # noqa: E402
except ModuleNotFoundError:  # direct ``python scripts/run_sim_smoke.py`` execution
    from run_metadata import collect_run_provenance, sha256_file  # noqa: E402

from cgpsn.sim_perception import (
    _resolve_target_image, VisualCropEncoder, TargetImageMatcher, _camera_extrinsics,
    _observe_into_graph, _inject_diagnostic_oracle_candidate,
)
from cgpsn.sim_routes import (
    _integrate_local_space, _resolve_local_waypoint, _navigation_region_options,
    _safe_route_lookahead,
)
from cgpsn.sim_clearance import (
    _depth_image, _band_clearance_m, _front_clearance_profile_m, _front_clearance_m,
    _side_clearance_profile_m, _lateral_escape_choice, _angled_heading_candidates,
    _directional_clearance, _vertical_clearance_m, _vertical_clearance_profile_m,
    _vertical_escape_choice, _clearance_limited_step, _bounded_vertical_moves,
    _reobserved_motion_cap, _bounded_unknown_probe_step, _assess_fresh_horizontal_probe,
    _sweep_guard_enabled,
)
from cgpsn.first_step_navigation import (
    _bootstrap_scan_turns, _bootstrap_exit_direction, _first_steps, _step_towards,
    _first_step_regions, _current_target_crop, _confirmation_look,
)


def GroundingDINODetector(**kwargs):
    from conceptgraphs_uav.groundingdino_detector import FANTASYCITY_CLASSES, GroundingDINODetector as Detector
    return Detector(classes=list(FANTASYCITY_CLASSES), **kwargs)


class MapPlanningClient(OpenAICompatibleClient):
    """PSN's same HTTP/config/retry implementation with map-specific messages."""

    def __init__(self, config: ModelClientConfig, *, online_reward_feedback_enabled: bool = True):
        super().__init__(config)
        self.online_reward_feedback_enabled = bool(online_reward_feedback_enabled)

    def __call__(self, payload: Mapping[str, Any]) -> str:
        payload = dict(payload)
        payload["online_reward_feedback_enabled"] = self.online_reward_feedback_enabled
        return super().__call__(payload)

    @staticmethod
    def _messages(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
        reward_feedback_enabled = bool(
            payload.get("online_reward_feedback_enabled", True)
        )
        planner_payload = {
            key: value for key, value in payload.items()
            if key != "online_reward_feedback_enabled"
        }
        reward_instruction = (
            "Use motion_feedback as online reward from recent actions: reward is based on "
            "signed waypoint progress toward a fixed observed goal anchor, a cost for every action, "
            "and configured collision penalty; last_skill_outcome carries the terminal skill "
            "reward (local skill success is +1, separate from task success). Prefer actions and skills that have recently "
            "produced positive waypoint progress. "
            if reward_feedback_enabled else
            "Ignore all numeric reward fields in map.motion_feedback and last_skill_outcome; "
            "this comparison condition has reward feedback disabled. Use turn_streak, "
            "translation_m, collision_count, and success/collision labels only as ordinary "
            "state and safety feedback. "
        )
        if payload.get("kind") in {"conceptgraph_target_verification", "llm_visual_grounding"}:
            return [
                {"role": "system", "content": planner_payload["policy"]},
                {"role": "user", "content": multimodal_content(planner_payload)},
            ]
        return [
            {"role": "system", "content": (
                (
                    "You are a scene-graph target selector. Read the task and the "
                    "paper-style object directory. Select only the most useful observed "
                    "object from allowed_target_ids. Semantic match matters more than "
                    "distance; confidence, repeated observations, and reachability are "
                    "tie-breakers. Do not choose a skill, route, scan, coordinate, or "
                    "finish state. Return JSON only: "
                    '{"target_id":"...","reason":"..."}'
                    if payload.get("kind") == "conceptgraph_target_selection" else
                    "You are a multimodal UAV task planner. Inspect the current RGB and "
                    "aligned metric-depth images, then invoke exactly one predefined skill. "
                    "Do not return individual actions; the executor runs each skill's action "
                    "sequence with safety checks. The global semantic map is absent during "
                    "ordinary decisions; choose inspect_global_graph when map context is "
                    "needed, then choose a navigation skill after the tool result. Use exact "
                    "IDs only when supplied; never invent nodes, regions, coordinates, or "
                    "evidence. Interpret turn_streak and translation_m as ordinary motion "
                    "state. " + reward_instruction +
                    "Return JSON only: {skill,target_id,region_id,reason}."
                )
            )},
            {"role": "user", "content": multimodal_content(planner_payload)},
        ]


def _jsonable_info(info: Mapping[str, Any]) -> dict[str, Any]:
    keys = ("success", "oracle_success", "within_success_radius", "collision", "done",
            "terminated", "truncated", "termination_reason", "distance_to_goal",
            "step", "move_distance")
    result = {}
    for key in keys:
        value = info.get(key)
        if isinstance(value, (str, bool, int, float)) or value is None:
            result[key] = value
    diagnostics = info.get("pose_diagnostics")
    if isinstance(diagnostics, Mapping):
        collision_info = diagnostics.get("collision_info")
        if isinstance(collision_info, Mapping):
            # ProjectAirSim's collision topic includes the object and hit
            # geometry. Keep it in the episode audit instead of reducing it to
            # a boolean, while filtering non-JSON values conservatively.
            result["collision_info"] = _jsonable_collision_info(collision_info)
    return result


def _jsonable_collision_info(info: Mapping[str, Any]) -> dict[str, Any]:
    """Return the useful scalar/vector fields from ProjectAirSim CollisionInfo."""
    result: dict[str, Any] = {}
    for key in ("has_collided", "object_name", "object_id", "time_stamp",
                "penetration_depth"):
        value = info.get(key)
        if isinstance(value, (str, bool, int, float)) or value is None:
            result[key] = value
    for key in ("actor_path", "component_path", "mesh_path", "body_setup_path", "scene_instance_id"):
        if isinstance(info.get(key), str):
            result[key] = info[key]
    for key in ("position", "impact_point", "normal"):
        value = info.get(key)
        if isinstance(value, Mapping):
            vector = []
            for axis in ("x", "y", "z"):
                raw = value.get(axis, value.get(axis + "_val"))
                if isinstance(raw, (int, float)):
                    vector.append(float(raw))
            if len(vector) == 3:
                result[key] = vector
        elif isinstance(value, (list, tuple)) and len(value) >= 3:
            try:
                result[key] = [float(axis) for axis in value[:3]]
            except (TypeError, ValueError):
                pass
    return result


def _move_failure_reason(
    *,
    simulator_success: bool = False,
    collision: bool = False,
    done: bool = False,
    stopped: bool = False,
    arrived: bool = False,
    blocked_reasons: list[str] | None = None,
    clearance_unknown: bool = False,
    plan_reason: str = "",
    displacement_m: float = 0.0,
    goal_progress_m: float = 0.0,
    action_budget_reached: bool = False,
) -> str:
    """Classify a bounded move without conflating lack of progress with finish."""
    if simulator_success:
        return "simulator_success"
    if collision:
        return "collision"
    if done or stopped:
        return "simulator_terminated"
    if arrived:
        return "arrived"
    # A depth-gated escape changes the pose and warrants replanning. Do not
    # permanently blacklist the region because the original heading failed.
    if goal_progress_m >= 0.10:
        return "partial_progress"
    if displacement_m >= 0.10:
        return "escape_progress"
    blocked_reasons = blocked_reasons or []
    if "local_sweep_blocked" in blocked_reasons:
        return "swept_volume_blocked"
    if "local_sweep_unknown" in blocked_reasons:
        return "swept_volume_unknown"
    if any("vertical_clearance" in reason for reason in blocked_reasons):
        return "vertical_clearance_blocked"
    if clearance_unknown:
        return "depth_unknown_or_insufficient"
    if plan_reason in {
        "no_connected_free_pose", "free_pose_does_not_make_progress",
        "no_route_lookahead_progress",
    }:
        return "no_connected_route"
    if action_budget_reached:
        return "action_budget"
    return "no_progress"


def _decision_map_snapshot(decision: Any, view: Any) -> dict[str, Any]:
    """Record the map choices available at a decision, without evaluator truth."""
    return {
        "map_step": int(view.map_step),
        "selected_skill": decision.skill,
        "selected_target_id": decision.target_id,
        "selected_region_id": decision.region_id,
        "target_candidates": [
            {
                "node_id": item["node_id"],
                "label": item["label"],
                "centroid": item["centroid"],
                "bbox_min": item.get("bbox_min"),
                "bbox_max": item.get("bbox_max"),
                "vertical_extent_m": item.get("vertical_extent_m"),
                "confidence": item["confidence"],
                "observations": item["observations"],
                "uncertainty_m": item["uncertainty_m"],
                "semantic_overlap": item["semantic_overlap"],
                "lifecycle": item["lifecycle"],
                "confirmation_ready": item.get("confirmation_ready", True),
            }
            for item in view.target_candidates
        ],
        "regions": [
            {
                "region_id": item["region_id"],
                "waypoint": item["waypoint"],
                "distance_m": item["distance_m"],
                "map_quality": item["map_quality"],
                "blocked": item["blocked"],
                "node_ids": item["node_ids"],
                "navigation_kind": item.get("navigation_kind"),
                **({"first_step_direction": item["first_step_direction"], "first_step_m": item["first_step_m"]}
                   if "first_step_direction" in item else {}),
                "navigation_reachable": item.get("navigation_reachable"),
                "semantic_anchor_reached": item.get("semantic_anchor_reached"),
                "route_cost_m": item.get("route_cost_m"),
                "frontier_unknown_neighbors": item.get("frontier_unknown_neighbors"),
            }
            for item in view.regions
        ],
    }


def _forward_step_cap(
    skill: str, candidate: Mapping[str, Any] | None, *,
    confirm_max_step_m: float, weak_confirm_max_step_m: float,
    explore_max_step_m: float = 1.0,
) -> tuple[float, str | None]:
    if skill == "explore_region":
        return explore_max_step_m, "exploration_cap"
    if skill == "confirm_target" and candidate is not None:
        if int(candidate.get("observations", 1)) < 2 and float(candidate.get("confidence", 0.0)) < 0.5:
            return min(confirm_max_step_m, weak_confirm_max_step_m), "single_view_low_confidence_candidate"
    return confirm_max_step_m, None


def _arrival_threshold(skill: str, standoff_m: float) -> float:
    """Account for local-grid quantization at the target-confirmation stop."""
    tolerance = 0.15 if skill == "confirm_target" else 0.0
    return float(standoff_m) + tolerance


def _target_standoff(requested_m: float, candidate: Mapping[str, Any] | None,
                     body_radius_m: float) -> float:
    """Leave the observed localization uncertainty outside the body envelope."""
    uncertainty = float((candidate or {}).get("uncertainty_m", 0.) or 0.)
    if not math.isfinite(uncertainty):
        uncertainty = 2.
    return max(min(float(requested_m), 1.5),
               max(0., uncertainty) + float(body_radius_m) + .25)


def _executable_target_options(candidates: list[dict[str, Any]], pose: list[float],
                                *, vertical_moves: int | None) -> list[dict[str, Any]]:
    """Keep high/low observed objects as approach leads when altitude is fixed."""
    result = []
    for item in candidates:
        candidate = dict(item)
        gap = abs(float(candidate["centroid"][2]) - float(pose[2]))
        candidate["vertical_gap_m"] = round(gap, 3)
        if vertical_moves == 0 and gap > 2.5:
            candidate["confirmation_ready"] = False
            candidate["approach_only_reason"] = "vertical_reposition_disabled"
        result.append(candidate)
    return result


def _new_vertical_nodes(before, after, *, frame_local):
    if not frame_local:
        return sorted(after.keys() - before.keys())
    # Current-frame graph IDs can be recycled or reordered on every action.
    return sorted(
        node_id for node_id, node in after.items()
        if not any(node["label"] == old["label"]
                   and math.dist(node["centroid"], old["centroid"]) <= .6
                   for old in before.values())
    )


def _fresh_target_evidence(
    prior: Mapping[str, Any] | None,
    candidates: list[Mapping[str, Any]],
    prior_candidate_ids: set[str] | None = None,
    arrived: bool = True,
) -> dict[str, Any]:
    """Find map evidence from a post-confirmation view without oracle labels."""
    prior_id = str((prior or {}).get("node_id", ""))
    if not prior:
        return {"found": False, "reason": "candidate_disappeared",
                "stage": "pre_arrival" if not arrived else "post_view"}
    if not arrived:
        return {"found": False, "reason": "never_arrived",
                "stage": "pre_arrival", "node_id": prior_id}
    prior_observations = int(prior.get("observations", 0))
    prior_label = str(prior.get("label", "")).lower()
    prior_centroid = np.asarray(prior.get("centroid", []), dtype=np.float32)
    prior_candidate_ids = prior_candidate_ids or {prior_id}
    for candidate in candidates:
        if str(candidate.get("node_id", "")) == prior_id and int(candidate.get("observations", 0)) > prior_observations:
            return {"found": True, "reason": "same_node_observation_increased",
                    "node_id": prior_id}
    for candidate in candidates:
        centroid = np.asarray(candidate.get("centroid", []), dtype=np.float32)
        if centroid.shape != (3,) or prior_centroid.shape != (3,):
            continue
        if str(candidate.get("label", "")).lower() != prior_label:
            continue
        if str(candidate.get("node_id", "")) in prior_candidate_ids:
            continue
        if float(np.linalg.norm(centroid - prior_centroid)) > 2.5:
            continue
        if int(candidate.get("observations", 0)) < 2:
            continue
        return {"found": True, "reason": "nearby_stable_same_label_node",
                "node_id": str(candidate.get("node_id", ""))}
    return {"found": False, "reason": "not_redetected", "stage": "post_view",
            "node_id": prior_id}


def _llm_client(config_path: Path, *, online_reward_feedback_enabled: bool = True) -> OpenAICompatibleClient:
    config = ModelClientConfig.from_json(config_path)
    return MapPlanningClient(
        config, online_reward_feedback_enabled=online_reward_feedback_enabled
    )


def main() -> None:
    if "--tuned-policy" not in sys.argv:
        from cgpsn.seed_runner import main as run_seed
        return run_seed()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tuned-policy", action="store_true")
    parser.add_argument("--execution-aware-skills", action="store_true",
                        help="opt-in v8: route-aligned body-axis motion, intermediate goals and no-op guard")
    parser.add_argument("--grounded-descent-moves", type=int, default=0,
                        help="separate opt-in goal-directed Down-depth descent budget, not vertical confirmation probes")
    parser.add_argument("--experimental-skill-control", action="store_true",
                        help="opt into unproven v7 goal budgets and distinct confirmation views")
    parser.add_argument("--task-file", type=Path,
                        default=Path(os.environ.get("CGPSN_TASK_FILE", "/DATA/DATANAS1/AerialDojo/SemanticOGS/ID_TESTS/1_BaseTasks/N_Island_0_B_Test/Task.json")))
    parser.add_argument("--task-id", help="select a fixed episode ID from --task-file")
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model.local.json")
    parser.add_argument("--scene-config", type=Path,
                        help="scene config expected by the evaluation service")
    parser.add_argument("--provenance-json", type=Path,
                        help="precomputed local asset/source hashes from run_pilot_eval")
    parser.add_argument("--manifest-sha256", help="optional pilot-manifest digest for run provenance")
    parser.add_argument("--aerialdojo-python", type=Path,
                        default=Path(os.environ.get("CGPSN_AERIALDOJO_SOURCE", "/DATA/DATANAS1/AerialDojo/AerialDojo")))
    parser.add_argument("--projectairsim-python", type=Path,
                        default=None,
                        help="optional ProjectAirSim site-packages directory; active interpreter is used by default")
    add_simulation_options(parser)
    parser.add_argument("--max-actions", type=int, default=24)
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/smoke_1episode.json")
    parser.add_argument("--dry-plan", action="store_true", help="skip simulator; call planner on a single captured graph JSON")
    parser.add_argument("--graph", type=Path, help="required with --dry-plan")
    parser.add_argument("--pose", type=float, nargs=3, help="required with --dry-plan")
    parser.add_argument("--task", help="override the selected task's description")
    parser.add_argument(
        "--diagnostic-oracle-candidate", action="store_true",
        help="diagnostic only: inject evaluator goal as a grounded map candidate",
    )
    parser.add_argument(
        "--vertical-probe-moves", type=int, default=0,
        help="override bounded vertical confirmation probes; 0 disables them",
    )
    parser.add_argument("--success-first-skills", action="store_true",
                        help="v9: prioritize navigation progress and bounded RGB-D exploration")
    parser.add_argument("--evidence-aware-skills", action="store_true",
                        help="v10: v9 movement with five-view semantics, recent instance evidence and diverse candidates")
    args = parser.parse_args()
    validate_llm_visual_grounding(parser, args)
    if args.llm_visual_grounding and (args.diagnostic_oracle_candidate or args.dry_plan):
        parser.error("--llm-visual-grounding requires live images and cannot use injected target coordinates")
    if args.evidence_aware_skills:
        args.success_first_skills = True
    if args.first_step_skills and (args.success_first_skills or args.experimental_skill_control or args.execution_aware_skills
                                  or args.disable_horizontal_depth_gate or args.disable_sweep_guard):
        parser.error("--first-step-skills requires the standard executor and both horizontal safety checks")
    if sum((args.execution_aware_skills, args.experimental_skill_control, args.success_first_skills)) > 1:
        parser.error("v7, v8 and v9 must be evaluated separately")
    if args.success_first_skills and not (args.up_camera and args.multiview_observation):
        parser.error("v9 requires multiview observation and a configured UpCamera")
    if not 0 <= args.grounded_descent_moves <= 8:
        parser.error("--grounded-descent-moves must be in [0, 8]")

    if args.max_reobservations < 0 or args.max_reobservations > 12:
        raise SystemExit("--max-reobservations must be in [0, 12]")
    if not 0.0 <= args.collision_penalty <= 1.0:
        raise SystemExit("--collision-penalty must be in [0, 1]")

    # Imports and configuration checks happen before opening any UE scene.
    reward_feedback_enabled = not args.disable_online_reward_feedback
    request_client = _llm_client(
        args.model_config,
        online_reward_feedback_enabled=reward_feedback_enabled,
    )
    layered_grid = None
    if args.layered_grid:
        from cgpsn.layered_grid import LayeredGrid
        layered_grid = LayeredGrid(
            args.output.parent / "grid_views" / args.output.stem,
            resolution_m=args.local_map_resolution, max_range_m=args.local_map_max_range,
            body_radius_m=max(args.local_map_body_radius, args.sweep_body_radius),
            body_half_height_m=args.horizontal_body_half_height,
        )
    planner = RetryingPlanner(JsonLLMPlanner(
        request_client, allow_global_graph=not args.no_graph_memory,
        egocentric_graph=args.egocentric_graph, layered_grid=layered_grid,
    ))
    target_verifier = VisualTargetVerifier(request_client)
    memory, skills = GlobalMapMemory(
        cell_size_m=10.0,
        max_exploration_distance_m=args.max_exploration_distance,
        min_confirmation_observations=args.min_confirm_observations,
        single_view_confirmation_confidence=args.single_view_confirm_confidence,
        max_reobservations=args.max_reobservations, evidence_aware=args.evidence_aware_skills,
    ), SkillLibrary()
    agent = ConceptGraphPSNAgent(memory, skills, planner)
    if args.first_step_skills:
        skills.get("explore_region").action_sequence = [
            {"op": "rank_directions_with_checked_first_step"},
            {"op": "move_along_selected_direction", "max_steps": 4, "max_step_m": args.first_step_max_m,
             "recheck_after_each_action": True}, {"op": "replan_on_new_candidate_or_blockage"}]
        skills.get("confirm_target").action_sequence = [
            {"op": "approach_observation_pose", "respect_target_standoff": True},
            {"op": "verify_current_same_node_crop_or_look_once"},
            {"op": "retry_from_distinct_viewpoint_or_defer"}]
    if args.success_first_skills:
        agent.skills.get("confirm_target").parameters["max_attempts"] = 3.
    if args.vertical_probe_moves is not None:
        agent.skills.get("confirm_target").parameters["vertical_probe_moves"] = float(args.vertical_probe_moves)

    if args.dry_plan:
        if not args.graph or not args.pose:
            parser.error("--dry-plan requires --graph and --pose")
        graph = json.loads(args.graph.read_text(encoding="utf-8"))
        decision, view = agent.decide(graph, args.pose, args.task or "find the described object")
        print(json.dumps({"decision": decision.to_dict(), "map": view.to_dict()}, ensure_ascii=False, indent=2))
        return

    if args.provenance_json:
        provenance = json.loads(args.provenance_json.read_text(encoding="utf-8"))
    elif args.llm_visual_grounding:
        provenance = collect_run_provenance(ROOT, use_detector=False)
    else:
        provenance = collect_run_provenance(ROOT)
    pilot_run_configuration = provenance.pop("pilot_run_configuration", None)
    scene_config_path = Path(provenance["scene_config_path"])
    if not scene_config_path.is_file() or sha256_file(scene_config_path) != provenance["scene_config_sha256"]:
        raise SystemExit("the scene config differs from the evaluation preflight provenance")
    if args.scene_config and args.scene_config.resolve() != scene_config_path.resolve():
        raise SystemExit("--scene-config does not match the preflight scene config path")

    if args.projectairsim_python:
        sys.path.insert(0, str(args.projectairsim_python))
    sys.path.insert(0, str(args.aerialdojo_python))
    from AerialDojo.env_uav import SimpleUAVEnv, UAVEnvConfig
    tasks = load_task_file(args.task_file)
    if args.task_id:
        tasks = [item for item in tasks
                 if str(item.get("episode_id", item.get("task_id", ""))) == str(args.task_id)]
    else:
        tasks = tasks[:1]
    if not tasks:
        raise SystemExit("task file contains no tasks")
    if args.sim_connect_timeout <= 0:
        raise SystemExit("--sim-connect-timeout must be positive")
    if not 0.0 < args.confirm_max_forward_step <= 1.0:
        raise SystemExit("--confirm-max-forward-step must be in (0, 1]")
    if not 0.0 < args.weak_confirm_max_forward_step <= 1.0:
        raise SystemExit("--weak-confirm-max-forward-step must be in (0, 1]")
    if not 0.0 <= args.explore_clearance_reserve <= 10.0:
        raise SystemExit("--explore-clearance-reserve must be in [0, 10]")
    if not 0.0 <= args.confirm_clearance_reserve <= 10.0:
        raise SystemExit("--confirm-clearance-reserve must be in [0, 10]")
    if not 0.0 <= args.vertical_clearance_reserve <= 10.0:
        raise SystemExit("--vertical-clearance-reserve must be in [0, 10]")
    if not 0.0 < args.vertical_max_step <= 0.5:
        raise SystemExit("--vertical-max-step must be in (0, 0.5]")
    if not 0.0 < args.max_exploration_distance <= 100.0:
        raise SystemExit("--max-exploration-distance must be in (0, 100]")
    if args.min_confirm_observations < 1:
        raise SystemExit("--min-confirm-observations must be positive")
    if not 0.0 <= args.single_view_confirm_confidence <= 1.0:
        raise SystemExit("--single-view-confirm-confidence must be in [0, 1]")
    if args.multiview_detection and not (args.multiview_observation or args.up_camera):
        raise SystemExit("--multiview-detection requires --multiview-observation")
    if args.vertical_probe_moves is not None and not 0 <= args.vertical_probe_moves <= 16:
        raise SystemExit("--vertical-probe-moves must be in [0, 16]")
    if not 0.1 <= args.local_map_resolution <= 2.0:
        raise SystemExit("--local-map-resolution must be in [0.1, 2]")
    if not 1.0 <= args.local_map_max_range <= 65.0:
        raise SystemExit("--local-map-max-range must be in [1, 65]")
    if not 0.1 <= args.local_map_body_radius <= 3.0:
        raise SystemExit("--local-map-body-radius must be in [0.1, 3]")
    if not 0.1 <= args.sweep_body_radius <= 3.0:
        raise SystemExit("--sweep-body-radius must be in [0.1, 3]")
    if not .1 <= args.horizontal_body_half_height <= 1.0:
        raise SystemExit("--horizontal-body-half-height must be in [0.1, 1]")
    if not 0.1 <= args.local_map_max_snap <= 10.0:
        raise SystemExit("--local-map-max-snap must be in [0.1, 10]")
    if not 0.5 <= args.local_map_max_path <= 50.0:
        raise SystemExit("--local-map-max-path must be in [0.5, 50]")
    task = tasks[0]
    task_text = args.task or str(task.get("description") or task.get("task") or "find the target")
    target_label = str(task.get("category") or task.get("goal_true_name") or task.get("Landmark") or task_text)
    target_image_path = _resolve_target_image(task, args.target_image_root) if args.use_target_image else None
    target_matcher = None
    if args.use_target_image and target_image_path is not None and not args.llm_visual_grounding:
        try:
            target_matcher = TargetImageMatcher(
                target_image_path, args.device, args.target_clip_root
            )
            print(f"Target image matching enabled: {target_image_path}", flush=True)
        except Exception as exc:
            print(f"Target image matching unavailable ({exc!r}); using text detections", flush=True)
    elif args.use_target_image and target_image_path is None and not args.llm_visual_grounding:
        print("Target image matching requested but no reference crop was found; using text detections", flush=True)
    target_image_reference = (
        JsonLLMPlanner._image_payload(target_image_path.read_bytes())
        if target_image_path is not None else None
    )
    if args.llm_visual_grounding and args.use_target_image and target_image_reference is None:
        raise SystemExit("--llm-visual-grounding: requested target reference image is missing or unreadable")
    if target_image_reference is not None or args.llm_visual_grounding:
        # The allowed task category bridges detector labels (e.g. "box") and
        # descriptive synonyms ("electrical cabinet") in candidate retrieval.
        # This supplies no evaluator location or hidden instance coordinates.
        task_text += f" Target category: {target_label}."
    config = UAVEnvConfig(
        server_host="127.0.0.1", server_port=args.server_port, gpu_id=args.gpu_id,
        connect_timeout=args.sim_connect_timeout,
        reuse_existing_scenes=args.reuse_existing_scenes,
        batch_size=1, max_steps=args.max_actions, success_distance=3.0,
        cameras=(("0", "1", "2", "3", "UpCamera") if args.up_camera else
                 ("0", "1", "2", "3") if args.multiview_observation else ("0",)),
        motion_mode="teleport", rgb_mode="png", depth_mode="float32_m",
        terminate_on_success=not args.active_stop, scene_config_name="scene_collision.jsonc",
        teleport_settle_seconds=0.15,
    )
    crop_encoder = VisualCropEncoder(args.device, args.target_clip_root) if args.evidence_aware_skills else None
    env = SimpleUAVEnv(tasks=[task], config=config)
    detector = None if args.llm_visual_grounding else GroundingDINODetector(device=args.device)
    builder = ConceptGraphBuilder(fov_degrees=90.0, point_stride=8,
                                  association_threshold=.73 if args.llm_visual_grounding else .58)
    builder.scene_graph.evidence_aware = args.evidence_aware_skills or args.llm_visual_grounding
    def capture_grounding(payload, action_count, *, fallback=False):
        if len(grounder.audit) > args.capture_grounding_views:
            return
        folder = args.output.parent / "grounding_views" / args.output.stem
        folder.mkdir(parents=True, exist_ok=True)
        suffix = "_down" if fallback else ""
        destination = folder / f"{action_count:03d}{suffix}.json"
        temporary = destination.with_suffix(".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        temporary.replace(destination)

    grounder = (LLMVisualGrounder(request_client, builder, task_text, target_label,
                                 capture_grounding if args.capture_grounding_views else None,
                                 adaptive_down=args.adaptive_grounding_down)
                if args.llm_visual_grounding else None)
    live_confirmation = (LiveTargetConfirmation(target_verifier, task_text, reacquisition=args.target_reacquisition)
                         if grounder else None)
    altitude_approach = TargetAltitudeApproach() if args.target_altitude_approach else None
    from cgpsn.target_evidence import TargetEvidenceMemory
    evidence_memory = TargetEvidenceMemory()
    local_space = LocalFreeSpaceMap(
        resolution_m=args.local_map_resolution,
        max_range_m=args.local_map_max_range,
        body_radius_m=max(args.local_map_body_radius, args.sweep_body_radius),
        body_half_height_m=args.horizontal_body_half_height,
    )
    progress_tracker = NavigationProgress(
        max_goal_actions=24 if args.success_first_skills else 32 if args.experimental_skill_control else None,
        max_unproductive_skills=3 if args.experimental_skill_control else None,
        max_idle_skills=2 if args.execution_aware_skills or args.success_first_skills else None,
        three_dimensional=args.success_first_skills,
    )
    agent.memory.spatial_navigation_cooldowns = (args.experimental_skill_control or args.execution_aware_skills
                                                 or args.success_first_skills or args.progress_recovery_skill)
    actions, decisions, outcomes, motion_checks, action_trace = [], [], [], [], []
    local_waypoint_plans = []
    decision_map_audit = []
    observation_audit = []
    observed_headings = []
    vertical_escape_attempts = 0
    grounded_descent_count = 0
    sweep_block_counts: dict[str, int] = {}
    confirmed_target_views: dict[str, list[list[float]]] = {}
    pending_confirmation_view = {}
    confirmation_envelope = None

    def reset_graph_memory_for_current_observation() -> None:
        """Keep only current-frame semantic evidence for the graph ablation."""
        if not args.no_graph_memory:
            return
        builder.scene_graph = type(builder.scene_graph)()
        builder.scene_graph.evidence_aware = args.evidence_aware_skills or args.llm_visual_grounding
        builder._next_node_index = 0
        reobserve_attempts = agent.memory.reobserve_attempts
        agent.memory = GlobalMapMemory(
            cell_size_m=10.0,
            max_exploration_distance_m=args.max_exploration_distance,
            min_confirmation_observations=args.min_confirm_observations,
            single_view_confirmation_confidence=args.single_view_confirm_confidence,
            max_reobservations=args.max_reobservations,
            evidence_aware=args.evidence_aware_skills,
        )
        # The scan budget belongs to the episode, including current-frame-only runs.
        agent.memory.reobserve_attempts = reobserve_attempts
        agent.memory.spatial_navigation_cooldowns = False
        if grounder:
            grounder.builder = builder

    def observe(raw_observation: Mapping[str, Any], step: int) -> dict[str, Any]:
        reset_graph_memory_for_current_observation()
        if grounder:
            state = raw_observation.get("state") or raw_observation.get("sensors", {}).get("state", {})
            pose = np.asarray(state.get("position", []), dtype=float)
            if pose.shape != (3,) or not np.isfinite(pose).all():
                raise RuntimeError("simulator observation has invalid pose")
            observation = {"raw": raw_observation, "pose": pose.tolist(), "candidate_evidence": {},
                           "graph": builder.finalize(near_distance=30.).to_dict()}
        else:
            observation = _observe_into_graph(
                raw_observation, detector, builder, target_label, step,
                multiview_detection=args.multiview_detection,
                vertical_detection=args.success_first_skills or (args.vertical_search_skill and args.up_camera),
                target_matcher=target_matcher,
                target_label=target_label, evidence_aware=args.evidence_aware_skills, crop_encoder=crop_encoder,
            )
        # Load the immutable image once; CLIP initialization is independent
        # of sending the reference to the planner and verifier.
        observation["target_image_reference"] = target_image_reference
        if args.first_step_skills or args.progress_recovery_skill or args.vertical_search_skill:
            observation["current_crops"] = observation["candidate_evidence"]
        if args.evidence_aware_skills:
            observation["candidate_evidence"] = evidence_memory.update(
                observation["candidate_evidence"], step, observation["pose"])
        if args.diagnostic_oracle_candidate:
            _inject_diagnostic_oracle_candidate(observation, task)
        state = raw_observation.get("state", {})
        quaternion = state.get("orientation", state.get("quaternionr", []))
        try:
            yaw = yaw_from_quaternion_xyzw(quaternion)
        except (TypeError, ValueError):
            pass
        else:
            observed_headings.append((list(observation["pose"]), yaw))
        observation_audit.append({
            "step": int(step),
            "detection_count": int(observation.get("detection_count", 0)),
            "detections": observation.get("detections", []),
            "graph_node_count": len(observation.get("graph", {}).get("nodes", [])),
            "oracle_candidate_injected": bool(args.diagnostic_oracle_candidate),
            "target_image": observation.get("target_image"),
        })
        return observation

    started = time.monotonic()

    def feedback_reward(value: float) -> float:
        """Return the reward value delivered to adaptive planner/skill state."""
        return float(value) if reward_feedback_enabled else 0.0

    current = None
    info = {}
    try:
        raw = env.reset(batch=[task])[0]
        initial_eval_distance = raw.get("distance_to_goal")
        if args.active_stop:
            info = dict(raw)
        current = observe(raw, 0)
        active_explorer = ActiveExplorer(current["pose"], radius_m=args.sweep_body_radius,
                                         half_height_m=args.horizontal_body_half_height)
        _integrate_local_space(local_space, current, layered_grid)
        # Startup always executes this scan. Record it explicitly rather than
        # asking the LLM for an unrelated skill and then executing a scan under
        # that skill's name. Model-selected skills run in the executor below.
        view = agent.memory.view(current["graph"], current["pose"], task_text)
        scan_profile = agent.skills.get("initial_scan")
        decision = Decision(
            skill="initial_scan", target_id=None, region_id=None,
            target_position=None, region_waypoint=None,
            parameters=dict(scan_profile.parameters),
            reason="bootstrap the observed map with the initial scan",
            map_step=view.map_step, skill_version=scan_profile.version,
            planner_diagnostics={"decision_source": "initial_scan_bootstrap", "fallback": False},
        )
        decisions.append(decision.to_dict())
        decisions[-1]["action_count_before"] = len(actions)
        decisions[-1]["action_sequence"] = agent.skills.get(decision.skill).action_sequence
        decision_map_audit.append(_decision_map_snapshot(decision, view))

        scan_turns = _bootstrap_scan_turns(
            local_space, current["pose"], args.sweep_body_radius,
            multiview_detection=args.multiview_detection, parameters=decision.parameters,
        )
        if args.success_first_skills:
            scan_turns = [90.]
        if args.adaptive_bootstrap_scan:
            scan_turns = scan_turns[:2]
            decisions[-1]["bootstrap_exit_direction"] = None
        decisions[-1]["parameters"]["near_field_scan_turns_deg"] = scan_turns
        scan_success, info = True, {}
        scan_actions_before = len(actions)
        for turn_degrees in scan_turns:
            if len(actions) >= args.max_actions:
                scan_success = False
                break
            if args.adaptive_bootstrap_scan:
                direction = _bootstrap_exit_direction(
                    local_space, current["pose"], current["raw"], args.sweep_body_radius,
                    args.horizontal_body_half_height, args.explore_clearance_reserve,
                    allow_unknown_probe=args.bounded_unknown_probes or args.success_first_skills)
                if direction:
                    decisions[-1]["bootstrap_exit_direction"] = direction
                    break
            raw_batch, _, dones, infos = env.step(
                ["rotl"], step_sizes=[turn_degrees],
                is_fixed=False,
            )
            raw = raw_batch[0]
            info = {**raw, **(infos[0] if infos else {})}
            if dones:
                info["done"] = bool(dones[0])
            before_pose = list(current["pose"])
            actions.append("rotl")
            state_after = raw.get("state", {})
            action_trace.append({
                "index": len(actions), "action": "rotl", "step_size": turn_degrees,
                "pose_before": before_pose,
                "pose_after": state_after.get("position"),
                "collision": bool(info.get("collision")),
                "done": bool(info.get("done")),
                "distance_to_goal": info.get("distance_to_goal"),
            })
            scan_collision = bool(info.get("collision"))
            scan_reward = -0.01 - args.collision_penalty * float(scan_collision)
            agent.record_motion_feedback(
                action="rotl", progress_m=0.0, reward=feedback_reward(scan_reward),
                collision=scan_collision,
            )
            action_trace[-1].update({"waypoint_progress_m": 0.0,
                                     "online_reward": round(scan_reward, 4),
                                     "reward_feedback_value": round(feedback_reward(scan_reward), 4)})
            if bool(info.get("collision")) or (dones and dones[0]):
                scan_success = False
                break
            if not scan_success or len(actions) >= args.max_actions:
                break
            current = observe(raw, len(actions))
            _integrate_local_space(local_space, current, layered_grid)
        agent.record_outcome(decision, success=scan_success,
                             collision=bool(info.get("collision")),
                             reward=feedback_reward(outcome_reward(
                                 scan_success, bool(info.get("collision")),
                                 collision_penalty=args.collision_penalty,
                             )))
        outcomes.append({
            "skill": decision.skill,
            "success": scan_success,
            "collision": bool(info.get("collision")),
            "actions_executed": len(actions) - scan_actions_before,
            "execution_reason": "completed" if scan_success else "simulator_terminated",
        })
        # The planner receives RGB-D at each high-level decision and selects a
        # macro skill whose actions are executed and checked locally.
        decision2, view2 = None, None
        def take_action(action_name: str, step_size: float | None = None) -> bool:
            nonlocal raw, current, info
            if len(actions) >= args.max_actions or progress_tracker.stall_reason:
                return False
            if confirmation_envelope is not None and action_name in HORIZONTAL_OFFSETS:
                heading = yaw_from_quaternion_xyzw(current["raw"].get("state", {}).get("orientation", []))
                heading += HORIZONTAL_OFFSETS[action_name]
                endpoint = list(current["pose"])
                if step_size is None:
                    return False
                endpoint[0] += float(step_size) * math.cos(heading)
                endpoint[1] += float(step_size) * math.sin(heading)
                if not segment_outside_target(current["pose"], endpoint,
                                              confirmation_envelope["target_center"],
                                              confirmation_envelope["target_standoff_m"]):
                    motion_checks.append({"action": action_name, "requested_step_m": step_size,
                                          "allowed": False, "final_action_gate": True,
                                          "blocked_reason": "target_uncertainty_envelope"})
                    return False
            sweep_evidence = None
            if not args.disable_sweep_guard:
                sweep_evidence = assess_horizontal_action(
                    local_space, current["pose"], yaw_from_quaternion_xyzw(
                        current["raw"].get("state", {}).get("orientation", [])
                    ), action_name, step_size, args.sweep_body_radius,
                )
                if (args.success_first_skills or args.bounded_unknown_probes) and sweep_evidence is not None:
                    fresh = motion_evidence(current["raw"], action_name,
                                            radius_m=args.sweep_body_radius,
                                            half_height_m=args.horizontal_body_half_height)
                    if step_size is None:
                        motion_checks.append({"action": action_name, "requested_step_m": step_size,
                                              "allowed": False, "final_action_gate": True,
                                              "blocked_reason": "fresh_body_depth_gate", "depth_evidence": fresh})
                        return False
                    if args.bounded_unknown_probes and not args.success_first_skills and sweep_evidence["status"] != "unknown":
                        gate = {"allowed": sweep_evidence["status"] == "clear",
                                "step_m": step_size if sweep_evidence["status"] == "clear" else 0.0,
                                "evidence": sweep_evidence,
                                "blocked_reason": None if sweep_evidence["status"] == "clear" else "local_sweep_blocked"}
                    else:
                        gate = _assess_fresh_horizontal_probe(
                            local_space, current["pose"], yaw_from_quaternion_xyzw(
                                current["raw"].get("state", {}).get("orientation", [])
                            ), action_name, step_size, args.sweep_body_radius, fresh["step_m"],
                        )
                    sweep_evidence = gate["evidence"]
                    if not gate["allowed"]:
                        motion_checks.append({"action": action_name, "requested_step_m": step_size,
                                              "allowed": False, "final_action_gate": True,
                                              "blocked_reason": gate["blocked_reason"],
                                              "sweep_evidence": sweep_evidence,
                                              "depth_evidence": fresh})
                        return False
                    step_size = gate["step_m"]
                elif sweep_evidence is not None and sweep_evidence["status"] != "clear":
                    motion_checks.append({
                        "action": action_name, "requested_step_m": step_size,
                        "allowed": False, "final_action_gate": True,
                        "blocked_reason": "local_sweep_" + sweep_evidence["status"],
                        "sweep_evidence": sweep_evidence,
                    })
                    return False
            if (args.success_first_skills or args.vertical_search_skill) and action_name in ("ascend", "descend"):
                fresh = motion_evidence(current["raw"], action_name, radius_m=args.sweep_body_radius,
                                        half_height_m=args.horizontal_body_half_height,
                                        vertical_reserve_m=max(.60, args.vertical_clearance_reserve)
                                        if args.vertical_search_skill else .60)
                if step_size is None or fresh["step_m"] + 1e-5 < step_size:
                    motion_checks.append({"action": action_name, "allowed": False, "final_action_gate": True,
                                          "blocked_reason": "true_vertical_depth_gate", "depth_evidence": fresh})
                    return False
            before_pose = list(current["pose"])
            observation_before = current["raw"]
            active_decision = decision2 or decision
            if step_size is None:
                raw_batch, _, dones, infos = env.step([action_name])
            else:
                raw_batch, _, dones, infos = env.step(
                    [action_name], step_sizes=[float(step_size)], is_fixed=False,
                )
            raw = raw_batch[0]
            info = {**raw, **(infos[0] if infos else {})}
            if dones:
                info["done"] = bool(dones[0])
            actions.append(action_name)
            state_after = raw.get("state", {})
            pose_diagnostics = info.get("pose_diagnostics")
            raw_collision_info = (
                pose_diagnostics.get("collision_info")
                if isinstance(pose_diagnostics, Mapping) else None
            )
            action_trace.append({
                "index": len(actions), "action": action_name,
                "step_size": step_size, "pose_before": before_pose,
                "pose_after": state_after.get("position"),
                "collision": bool(info.get("collision")),
                "collision_info": (
                    _jsonable_collision_info(raw_collision_info)
                    if isinstance(raw_collision_info, Mapping) else None
                ),
                "done": bool(info.get("done")),
                "distance_to_goal": info.get("distance_to_goal"),
                "sweep_evidence": sweep_evidence,
            })
            if info.get("collision"):
                action_trace[-1]["collision_evidence"] = save_collision_snapshot(
                    args.output.parent / "_collision" / args.output.stem,
                    observation_before,
                    action={**action_trace[-1], "motion_check": motion_checks[-1] if motion_checks else None},
                    local_space=local_space,
                )
            current = observe(raw, len(actions))
            _integrate_local_space(local_space, current, layered_grid)
            after_pose = list(current["pose"])
            if args.success_first_skills and math.dist(before_pose, after_pose) > .1:
                active_explorer.record(after_pose)
            navigation_progress = progress_tracker.record(after_pose)
            waypoint_progress = float(navigation_progress.get("signed_progress_m", 0.0))
            action_collision = bool(info.get("collision"))
            online_reward = navigation_reward(
                waypoint_progress, collision=action_collision,
                collision_penalty=args.collision_penalty,
            )
            agent.record_motion_feedback(
                action=action_name, progress_m=waypoint_progress,
                displacement_m=math.dist(before_pose, after_pose) if args.success_first_skills else distance_xy(before_pose, after_pose),
                reward=feedback_reward(online_reward), collision=action_collision,
            )
            action_trace[-1].update({
                "waypoint_progress_m": round(waypoint_progress, 4),
                "navigation_progress": navigation_progress,
                "decision_index": len(decisions) - 1,
                "online_reward": round(online_reward, 4),
                "reward_feedback_value": round(feedback_reward(online_reward), 4),
            })
            print(f"[action {len(actions)}/{args.max_actions}] "
                  f"skill={active_decision.skill} action={action_name} "
                  f"collision={action_collision} done={bool(info.get('done'))}", flush=True)
            return not bool(info.get("collision")) and not bool(info.get("done"))

        def yaw_now() -> float:
            state = current["raw"].get("state", {})
            quaternion = state.get("orientation", state.get("quaternionr", []))
            return yaw_from_quaternion_xyzw(quaternion)

        def reobserve_turn(degrees):
            """Choose the turn that best separates the new heading from nearby views."""
            pose, yaw = current["pose"], yaw_now()
            nearby = [heading for position, heading in observed_headings
                      if math.dist(position, pose) < .5]
            angle = math.radians(degrees)

            def novelty(heading):
                return min((abs((heading - seen + math.pi) % math.tau - math.pi)
                            for seen in nearby), default=0.)

            return "rotr" if novelty(yaw + angle) > novelty(yaw - angle) + 1e-6 else "rotl"

        def first_step_checks(reserve, max_step_m=.25):
            return _first_steps(local_space, current["pose"], yaw_now(), current["raw"],
                                args.sweep_body_radius, args.horizontal_body_half_height, reserve,
                                args.bounded_unknown_probes, max_step_m=max_step_m)

        inspected = []

        def look_once(key, turn, purpose):
            pose = list(current["pose"])
            if any(k == key and distance_xy(p, pose) < .5 and abs(p[2]-pose[2]) < .5 for k, p in inspected):
                return False
            inspected.append((key, pose))
            record = {"skill": decision2.skill, "goal_key": key, "purpose": purpose,
                      "pose": pose, "yaw_rad": yaw_now(), "turn": turn}
            motion_checks.append(record)
            before = len(actions)
            continued = take_action(*turn)
            record.update(executed=len(actions) > before, yaw_after_rad=yaw_now(),
                          current_target_crop=bool(_current_target_crop(current, decision2.target_id)))
            return continued

        def region_options(regions, pose):
            visits, blocked = agent.memory.visited_regions, agent.memory.blocked_regions
            if grounder:
                checks = first_step_checks(args.explore_clearance_reserve, args.first_step_max_m)
                motion_checks.append({"execution_mode": "region_shortlist", "pose": list(pose), "directions": checks})
                return _first_step_regions([], pose, checks, local_space, visits, blocked)
            if args.success_first_skills:
                return active_explorer.region_options(regions, pose, current["raw"], yaw_now(),
                                                      visited_regions=visits, blocked_regions=blocked)
            mapped = _navigation_region_options(local_space, pose, regions, max_snap_m=args.local_map_max_snap,
                max_path_m=args.local_map_max_path, visited_regions=visits, blocked_regions=blocked)
            if not args.first_step_skills:
                return mapped
            ids = {r["region_id"] for r in mapped}
            leads = mapped + [r for r in regions if r["region_id"] not in ids]
            checks = first_step_checks(args.explore_clearance_reserve, args.first_step_max_m)
            motion_checks.append({"execution_mode": "region_shortlist", "pose": list(pose), "directions": checks})
            return _first_step_regions(leads, pose, checks,
                                       local_space, visits, blocked, max_step_m=args.first_step_max_m)

        def vertical_escape() -> bool:
            """Move vertically once to leave a blocked horizontal corridor."""
            nonlocal vertical_escape_attempts
            if args.vertical_search_skill or vertical_escape_attempts >= 4:
                return False
            choice = _vertical_escape_choice(
                current["raw"], max_step_m=min(args.vertical_max_step, 0.25),
                reserve_m=min(args.vertical_clearance_reserve, 0.50),
            )
            if choice is None:
                return False
            check = {
                "skill": decision2.skill,
                "target_id": decision2.target_id,
                "region_id": decision2.region_id,
                "vertical_escape": True,
                **choice,
                "allowed": True,
            }
            motion_checks.append(check)
            vertical_escape_attempts += 1
            moved = take_action(choice["action"], choice["executed_step_m"])
            check["collision_after_action"] = bool(info.get("collision"))
            check["completed"] = moved
            return moved

        def orient_toward(waypoint: list[float]) -> bool:
            # At most four turns, each at most 90 degrees.
            for _ in range(4):
                pose = current["pose"]
                turn = turn_toward(yaw_now(), waypoint[0] - pose[0], waypoint[1] - pose[1])
                if turn is None:
                    return True
                if not take_action(turn[0], turn[1]):
                    return False
            return turn_toward(yaw_now(), waypoint[0] - current["pose"][0],
                               waypoint[1] - current["pose"][1]) is None

        def active_move_to(waypoint, standoff, max_moves):
            goal = [float(value) for value in waypoint]
            progress_tracker.begin(decision2.navigation_goal_key or "active_exploration", goal, current["pose"])
            actions_before = len(actions)
            distance_before = math.dist(current["pose"], goal)
            for _ in range(min(max_moves, 4)):
                if info.get("done") or len(actions) >= args.max_actions:
                    return False, True, "simulator_terminated"
                if progress_tracker.stall_reason:
                    return False, False, progress_tracker.stall_reason
                if math.dist(current["pose"], goal) <= standoff + .15:
                    return True, False, "arrived"
                steering_goal = list(goal)
                plan = _resolve_local_waypoint(local_space, current["pose"], goal,
                    max_snap_m=args.local_map_max_snap, max_path_m=args.local_map_max_path,
                    progressive=decision2.skill == "explore_region")
                route = plan.get("path") or []
                if plan["used"] and route:
                    lookahead = _safe_route_lookahead(local_space, current["pose"], route, 2., args.sweep_body_radius)
                    if lookahead is not None and distance_xy(lookahead, current["pose"]) > .5:
                        steering_goal[:2] = lookahead[:2]
                local_waypoint_plans.append({"skill": decision2.skill, "region_id": decision2.region_id,
                    "target_id": decision2.target_id, **plan, "execution_policy": "success_first_reactive_v9",
                    "execution_lookahead_waypoint": steering_goal})
                option = active_explorer.choose(current["raw"], current["pose"], yaw_now(), steering_goal,
                                                 standoff_m=standoff)
                turn = turn_toward(yaw_now(), goal[0] - current["pose"][0], goal[1] - current["pose"][1])
                if turn is not None and (option is None or option["progress_m"] < .02):
                    motion_checks.append({"skill": decision2.skill, "execution_mode": "bounded_heading_reacquisition",
                                          "allowed": True, "turn_action": turn[0], "turn_degrees": turn[1]})
                    if not take_action(turn[0], turn[1]):
                        return False, bool(info.get("done")), progress_tracker.stall_reason or "no_progress"
                    continue
                if option is None:
                    break
                motion_checks.append({"skill": decision2.skill, "target_id": decision2.target_id,
                    "region_id": decision2.region_id, "execution_mode": "success_first_depth_reactive_v9",
                    "allowed": True, **option})
                if not take_action(option["action"], option["step_m"]):
                    return False, bool(info.get("done")), progress_tracker.stall_reason or "no_progress"
            arrived = math.dist(current["pose"], goal) <= standoff + .15
            reason = ("arrived" if arrived else "partial_progress" if
                      distance_before - math.dist(current["pose"], goal) >= .1 else "escape_progress" if
                      len(actions) > actions_before else "execution_corridor_unavailable")
            reason = progress_tracker.finish_skill(reason, actions_executed=len(actions) - actions_before, goal_reached=arrived)
            return arrived, bool(info.get("done")), progress_tracker.stall_reason or reason

        def move_to(
            waypoint: list[float], standoff: float, max_moves: int
        ) -> tuple[bool, bool, str]:
            """Return arrival, stop state and a specific execution outcome."""
            if args.success_first_skills:
                return active_move_to(waypoint, standoff, max_moves)
            if decision2.navigation_goal_key and decision2.navigation_anchor:
                progress_tracker.begin(decision2.navigation_goal_key,
                                       decision2.navigation_anchor, current["pose"])
            start_pose = list(current["pose"])
            start_action_count = len(actions)
            start_motion_check = len(motion_checks)
            requested_goal = list(waypoint)
            requested_standoff = float(standoff)

            def finish_move(arrived: bool, stopped: bool = False) -> tuple[bool, bool, str]:
                checks = motion_checks[start_motion_check:]
                blocked = [str(item.get("blocked_reason")) for item in checks
                           if item.get("blocked_reason")]
                if args.experimental_skill_control or args.execution_aware_skills:
                    stopped = bool(stopped and (info.get("collision") or info.get("done")
                                                or len(actions) >= args.max_actions))
                displacement = math.hypot(
                    float(current["pose"][0]) - float(start_pose[0]),
                    float(current["pose"][1]) - float(start_pose[1]),
                )
                if arrived and math.hypot(
                    requested_goal[0] - current["pose"][0],
                    requested_goal[1] - current["pose"][1],
                ) > _arrival_threshold(decision2.skill, requested_standoff):
                    # A short route lookahead is not the requested region or
                    # target. Preserve the commitment and replan the next leg.
                    arrived = False
                if (progress_tracker.stall_reason and not info.get("collision")
                        and not info.get("done")):
                    return False, False, progress_tracker.stall_reason
                anchor = (progress_tracker.goals[progress_tracker.active_key].anchor
                          if progress_tracker.active_key else requested_goal)
                reason = _move_failure_reason(
                    goal_progress_m=distance_xy(start_pose, anchor) - distance_xy(current["pose"], anchor),
                    simulator_success=bool(info.get("success") or (not args.active_stop and info.get("within_success_radius"))),
                    collision=bool(info.get("collision")),
                    done=bool(info.get("done")), stopped=stopped, arrived=arrived,
                    blocked_reasons=blocked,
                    clearance_unknown=any(item.get("clearance_m") is None for item in checks),
                    plan_reason=plan_reason,
                    displacement_m=displacement,
                    action_budget_reached=len(actions) >= args.max_actions,
                )
                if (args.execution_aware_skills and "execution_corridor_unavailable" in blocked
                        and reason in {"no_progress", "depth_unknown_or_insufficient"}):
                    reason = "execution_corridor_unavailable"
                if not (info.get("collision") or info.get("done") or stopped):
                    reason = progress_tracker.finish_skill(
                        reason, actions_executed=len(actions) - start_action_count,
                        goal_reached=distance_xy(current["pose"], anchor) <= _arrival_threshold(
                            decision2.skill, requested_standoff))
                    if progress_tracker.stall_reason:
                        arrived = False
                return arrived, stopped, reason

            requested_waypoint = [float(value) for value in waypoint]
            local_plan = ({"used": False, "waypoint": requested_waypoint, "reason": "first_step_only"}
                          if args.first_step_skills else _resolve_local_waypoint(
                local_space, current["pose"], requested_waypoint,
                max_snap_m=args.local_map_max_snap,
                max_path_m=args.local_map_max_path,
                progressive=decision2.skill == "explore_region",
            ))
            # A snap that does not make the required progress is just the
            # current cell selected because it lies near a short goal. Keep
            # the semantic waypoint in that case so a skill cannot report an
            # arrival without approaching its target/region.
            requested_distance = math.hypot(
                requested_waypoint[0] - current["pose"][0],
                requested_waypoint[1] - current["pose"][1],
            )
            resolved_waypoint = local_plan["waypoint"]
            resolved_progress = math.hypot(
                resolved_waypoint[0] - current["pose"][0],
                resolved_waypoint[1] - current["pose"][1],
            )
            required_progress = max(0.0, requested_distance - float(standoff))
            if local_plan["used"] and required_progress > 0.1 and resolved_progress < min(
                0.25, required_progress
            ):
                local_plan = {
                    **local_plan,
                    "used": False,
                    "reason": "free_pose_does_not_make_progress",
                    "waypoint": requested_waypoint,
                }
            plan_reason = str(local_plan.get("reason", ""))
            route = list(local_plan.get("path", [])) if local_plan.get("used") else []
            local_corridor = False
            angled_recovery_attempts = 0
            if local_plan["used"] and route:
                # Use a short lookahead from the connected route.  Steering to
                # the A* endpoint directly would erase the obstacle detour.
                lookahead_distance = max(float(standoff) + 0.2, 1.0)
                lookahead = _safe_route_lookahead(
                    local_space, list(current["pose"]), route,
                    lookahead_distance, args.sweep_body_radius,
                )
                lookahead_from_pose = math.hypot(
                    lookahead[0] - current["pose"][0],
                    lookahead[1] - current["pose"][1],
                ) if lookahead is not None else 0.0
                if lookahead_from_pose > 0.25:
                    waypoint = list(lookahead)
                    local_corridor = True
                    # This is a free observation pose on a route, not an
                    # occupied object centroid. Object standoff must not stop
                    # us before reaching a short intermediate path segment.
                    standoff = min(standoff, 0.15)
                else:
                    local_plan = {
                        **local_plan,
                        "used": False,
                        "reason": "no_route_lookahead_progress",
                        "waypoint": requested_waypoint,
                    }
                    route = []
            local_waypoint_plans.append({
                "skill": decision2.skill,
                "target_id": decision2.target_id,
                "region_id": decision2.region_id,
                **local_plan,
                "execution_lookahead_waypoint": list(waypoint),
                "local_corridor": local_corridor,
            })
            if not args.first_step_skills and decision2.skill == "explore_region" and not local_plan["used"]:
                return finish_move(False)
            if decision2.skill == "confirm_target":
                vertical_gap = abs(float(waypoint[2]) - float(current["pose"][2]))
                max_gap = float(decision2.parameters.get("max_vertical_gap_m", 2.5))
                if vertical_gap > max_gap and args.vertical_search_skill:
                    motion_checks.append({"skill": decision2.skill, "target_id": decision2.target_id,
                                          "allowed": False, "blocked_reason": "vertical_gap_requires_replan",
                                          "vertical_gap_m": vertical_gap})
                    return False, False, "vertical_gap_requires_replan"
                if vertical_gap > max_gap:
                    # Reobserve after half-meter vertical increments to reduce
                    # swept-collision risk during altitude adjustment.
                    max_reposition_moves = _bounded_vertical_moves(
                        decision2.parameters.get("max_vertical_reposition_moves", 8),
                        args.vertical_probe_moves,
                    )
                    repositioned = 0
                    while repositioned < max_reposition_moves:
                        delta_z = float(waypoint[2]) - float(current["pose"][2])
                        if abs(delta_z) <= max_gap:
                            break
                        # AirSim/ProjectAirSim uses a downward-positive world Z
                        # axis: ``ascend`` decreases z and ``descend``
                        # increases it.  Convert the desired world-space delta
                        # accordingly instead of treating positive dz as up.
                        action = "descend" if delta_z > 0 else "ascend"
                        vertical_step = min(args.vertical_max_step, abs(delta_z))
                        vertical_clearance = _vertical_clearance_m(current["raw"])
                        executable_vertical_step = _clearance_limited_step(
                            vertical_clearance,
                            vertical_step,
                            reserve_m=args.vertical_clearance_reserve,
                            max_step_m=args.vertical_max_step,
                        )
                        motion_checks.append({
                            "skill": decision2.skill, "target_id": decision2.target_id,
                            "clearance_m": vertical_clearance,
                            "requested_step_m": vertical_step,
                            "executed_step_m": executable_vertical_step,
                            "clearance_reserve_m": args.vertical_clearance_reserve,
                            "allowed": executable_vertical_step > 0.0,
                            "blocked_reason": None if executable_vertical_step > 0.0
                            else "vertical_clearance_gate",
                            "vertical_reposition_action": action,
                            "vertical_step_m": executable_vertical_step,
                            "vertical_gap_before_m": abs(delta_z),
                        })
                        if executable_vertical_step <= 0.0:
                            memory.block_target(decision2.target_id, "vertical_clearance_blocked")
                            return finish_move(False)
                        if not take_action(action, executable_vertical_step):
                            return finish_move(False, True)
                        repositioned += 1
                    vertical_gap = abs(float(waypoint[2]) - float(current["pose"][2]))
                    if vertical_gap > max_gap:
                        memory.block_target(decision2.target_id, "vertical_gap_blocked")
                        motion_checks.append({
                            "skill": decision2.skill, "target_id": decision2.target_id,
                            "clearance_m": None, "requested_step_m": 0.0, "allowed": False,
                            "blocked_reason": "vertical_gap_blocked",
                            "vertical_gap_m": vertical_gap, "max_vertical_gap_m": max_gap,
                        })
                        return finish_move(False)
            if args.first_step_skills:
                exploring = decision2.skill == "explore_region"
                reserve = args.explore_clearance_reserve if exploring else args.confirm_clearance_reserve
                prior_ids = {item["node_id"] for item in view2.target_candidates}
                candidate = next((c for c in view2.target_candidates if c["node_id"] == decision2.target_id), None)
                cap, _ = _forward_step_cap(decision2.skill, candidate,
                    confirm_max_step_m=args.confirm_max_forward_step,
                    weak_confirm_max_step_m=args.weak_confirm_max_forward_step)
                cap = min(cap, args.first_step_max_m)
                for _ in range(min(4, max_moves)):
                    pose = current["pose"]
                    if distance_xy(pose, waypoint) <= _arrival_threshold(decision2.skill, standoff):
                        return finish_move(True)
                    checks = first_step_checks(reserve, cap)
                    step = _step_towards(checks, pose, waypoint, 0. if exploring else standoff, cap)
                    motion_checks.append({"skill": decision2.skill, "execution_mode": "first_step", "directions": checks,
                        "selected_step": step, "target_id": decision2.target_id, "region_id": decision2.region_id})
                    if not step:
                        if info.get("done") or len(actions) >= args.max_actions:
                            return finish_move(False, True)
                        # Only a missing view warrants a look; known obstacles need a different path.
                        turn = turn_toward(yaw_now(), waypoint[0]-pose[0], waypoint[1]-pose[1])
                        bearing = math.atan2(waypoint[1]-pose[1], waypoint[0]-pose[0])
                        unknown = not any(math.cos(yaw_now()+HORIZONTAL_OFFSETS[c["action"]]-bearing) >= .5
                                          and c["reason"] not in {"depth_unknown", "local_sweep_unknown", "fresh_body_depth_gate"}
                                          for c in checks)
                        if unknown and turn and look_once(decision2.navigation_goal_key, turn, "inspect_direction"):
                            continue
                        if info.get("done") or len(actions) >= args.max_actions:
                            return finish_move(False, True)
                        return False, False, "execution_corridor_unavailable"
                    if not take_action(step["action"], step["step_m"]):
                        if info.get("done") or len(actions) >= args.max_actions:
                            return finish_move(False, True)
                        return False, False, "execution_corridor_unavailable"
                    if distance_xy(pose, current["pose"]) < .10:
                        return False, False, "navigation_noop"
                    if exploring and set(current.get("current_crops", {})) - prior_ids:
                        seen = agent.memory.view(current["graph"], current["pose"], task_text).target_candidates
                        if any(c["node_id"] not in prior_ids for c in seen):
                            break
                return finish_move(distance_xy(current["pose"], waypoint) <= _arrival_threshold(decision2.skill, standoff))
            for _ in range(max_moves):
                pose = current["pose"]
                goal_distance = math.hypot(requested_goal[0] - pose[0],
                                           requested_goal[1] - pose[1])
                if goal_distance <= _arrival_threshold(decision2.skill, requested_standoff):
                    return finish_move(True)
                distance = math.hypot(waypoint[0] - pose[0], waypoint[1] - pose[1])
                # The connected-route lookahead is quantized to the local-map
                # resolution.  Treat a point within one small cell of the
                # confirmation standoff as arrived; otherwise a 1.50 m target
                # can remain at 1.50--1.55 m forever because the bounded step
                # is below the 0.10 m execution threshold.
                arrival_threshold = _arrival_threshold(decision2.skill, standoff)
                if distance <= arrival_threshold:
                    return finish_move(True)
                if args.execution_aware_skills and local_corridor and decision2.skill == "explore_region":
                    front = _front_clearance_profile_m(
                        current["raw"], radius_m=args.sweep_body_radius,
                        half_height_m=args.horizontal_body_half_height)
                    sides = _side_clearance_profile_m(
                        current["raw"], radius_m=args.sweep_body_radius,
                        half_height_m=args.horizontal_body_half_height)
                    option = select_route_action(
                        pose, yaw_now(), waypoint,
                        {"forward": _directional_clearance(front), **sides}, local_space,
                        standoff_m=standoff, reserve_m=args.explore_clearance_reserve,
                        radius_m=args.sweep_body_radius)
                    if option is not None:
                        motion_checks.append({"skill": decision2.skill, "region_id": decision2.region_id,
                            "target_id": decision2.target_id, "allowed": True,
                            "execution_mode": "route_aligned_body_axis", "body_axis_action": option["action"],
                            "clearance_m": option["clearance_m"], "executed_step_m": option["step_m"],
                            "clearance_reserve_m": args.explore_clearance_reserve,
                            "expected_waypoint_progress_m": option["progress_m"], "sweep_clear": True})
                        if not take_action(option["action"], option["step_m"]):
                            return finish_move(False, True)
                        continue
                if not orient_toward(waypoint):
                    return finish_move(False, True)
                pose = current["pose"]
                distance = math.hypot(waypoint[0] - pose[0], waypoint[1] - pose[1])
                step = bounded_translation(distance, standoff, config.action_settings.forward_step)
                if decision2.skill == "confirm_target":
                    # A free-route lookahead must never erase the independent
                    # target standoff, even when the local route passes nearer
                    # an uncertain semantic surface than its centroid suggests.
                    step = min(step, max(0., goal_distance - requested_standoff))
                if step <= 0.1:
                    return finish_move(distance <= arrival_threshold)
                # Semantic-map waypoints do not imply free space. Keep each
                # action bounded to one meter and gate it with fresh depth.
                step = min(step, 1.0)
                clearance_profile = _front_clearance_profile_m(current["raw"], radius_m=args.sweep_body_radius,
                                                     half_height_m=args.horizontal_body_half_height)
                clearance = _directional_clearance(clearance_profile)
                is_exploration = decision2.skill == "explore_region"
                reserve = (args.explore_clearance_reserve if is_exploration
                           else args.confirm_clearance_reserve)
                selected_candidate = next((item for item in (view2.target_candidates if view2 else [])
                                            if item["node_id"] == decision2.target_id), None)
                max_step, step_cap_reason = _forward_step_cap(
                    decision2.skill, selected_candidate,
                    confirm_max_step_m=args.confirm_max_forward_step,
                    weak_confirm_max_step_m=args.weak_confirm_max_forward_step,
                )
                executable_step = _clearance_limited_step(
                    clearance, step, reserve_m=reserve, max_step_m=max_step,
                ) if not args.disable_horizontal_depth_gate else min(step, max_step)
                if executable_step > 0.0:
                    executable_step = _reobserved_motion_cap(
                        executable_step,
                        local_corridor=local_corridor,
                        multiview_observation=args.multiview_observation,
                    )
                motion_checks.append({"skill": decision2.skill, "region_id": decision2.region_id,
                                     "target_id": decision2.target_id, "clearance_m": clearance,
                                     "clearance_profile_m": clearance_profile,
                                     "depth_gate_geometry": projected_horizontal_clearance(
                                         _depth_image(current["raw"]),
                                         radius_m=args.sweep_body_radius,
                                         half_height_m=args.horizontal_body_half_height,
                                         **horizontal_camera_parameters(current["raw"], 0)),
                                     "requested_step_m": step,
                                     "max_step_m": max_step,
                                     "step_cap_reason": step_cap_reason,
                                     "executed_step_m": executable_step,
                                     "clearance_reserve_m": reserve,
                                     "local_corridor": local_corridor,
                                     "reobserved_motion_cap_m": 1.0,
                                     "allowed": executable_step > 0.0})
                if executable_step <= 0.0:
                    if args.execution_aware_skills and decision2.skill == "explore_region":
                        motion_checks[-1]["blocked_reason"] = "execution_corridor_unavailable"
                        return finish_move(False)
                    # Multiview already observes both flanks. Prefer one
                    # checked sidestep to turning away and back on every move.
                    if args.multiview_observation:
                        side_clearance = _side_clearance_profile_m(current["raw"], radius_m=args.sweep_body_radius,
                                                     half_height_m=args.horizontal_body_half_height)
                        lateral = _lateral_escape_choice(
                            yaw_now(),
                            (waypoint[0] - pose[0], waypoint[1] - pose[1]),
                            side_clearance,
                            requested_step_m=min(0.5, step),
                            reserve_m=reserve,
                            allow_detour=True,
                        )
                        if lateral is not None:
                            lateral_clear = local_space.forward_sweep_clear(
                                current["pose"], lateral["side_yaw_rad"], lateral["step_m"],
                                clearance_m=args.sweep_body_radius,
                            )
                            motion_checks[-1].update({
                                "lateral_recovery_action": lateral["action"],
                                "lateral_recovery_step_m": lateral["step_m"],
                                "lateral_recovery_sweep_clear": lateral_clear,
                            })
                            if lateral_clear:
                                moved = take_action(lateral["action"], lateral["step_m"])
                                motion_checks[-1]["lateral_recovery_executed"] = moved
                                return finish_move(False, not moved)
                    # If the direct heading is blocked, try a small angular
                    # detour toward the same waypoint. Each candidate is
                    # screened against the local swept volume, then the UAV
                    # rotates and obtains fresh depth before any translation.
                    angle_trials = []
                    angled_moved = False
                    if args.multiview_observation and angled_recovery_attempts < 1:
                        candidates = _angled_heading_candidates(
                            yaw_now(), (waypoint[0] - pose[0], waypoint[1] - pose[1])
                        )
                        candidates.sort(key=lambda item: (
                            -float(clearance_profile.get(
                                "right" if item["offset_degrees"] > 0 else "left"
                            ) or 0.0),
                            abs(item["offset_degrees"]),
                            -item["waypoint_alignment"],
                        ))
                        for candidate in candidates:
                            if angled_recovery_attempts >= 1:
                                break
                            trial_step = min(0.4, step)
                            map_sweep_clear = local_space.forward_sweep_clear(
                                current["pose"], candidate["yaw_rad"], trial_step,
                                clearance_m=args.sweep_body_radius,
                            )
                            trial = {
                                "offset_degrees": candidate["offset_degrees"],
                                "waypoint_alignment": candidate["waypoint_alignment"],
                                "map_sweep_clear_before_turn": map_sweep_clear,
                            }
                            angle_trials.append(trial)
                            if not map_sweep_clear:
                                continue
                            angled_recovery_attempts += 1
                            turn = turn_toward(
                                yaw_now(), math.cos(candidate["yaw_rad"]),
                                math.sin(candidate["yaw_rad"]),
                            )
                            if turn is not None and not take_action(turn[0], turn[1]):
                                motion_checks[-1]["angled_recovery_trials"] = angle_trials
                                return finish_move(False, True)
                            fresh_profile = _front_clearance_profile_m(current["raw"], radius_m=args.sweep_body_radius,
                                                     half_height_m=args.horizontal_body_half_height)
                            fresh_clearance = _directional_clearance(fresh_profile)
                            angled_step = _clearance_limited_step(
                                fresh_clearance, trial_step,
                                # Recovery must retain the normal skill's
                                # margin; an angular detour is not permission
                                # to weaken the depth safety gate.
                                reserve_m=max(reserve, args.sweep_body_radius + 0.1),
                                max_step_m=trial_step,
                            )
                            fresh_sweep_clear = (
                                angled_step > 0.0
                                and local_space.forward_sweep_clear(
                                    current["pose"], yaw_now(), angled_step,
                                    clearance_m=args.sweep_body_radius,
                                )
                            )
                            trial.update({
                                "fresh_clearance_profile_m": fresh_profile,
                                "fresh_clearance_m": fresh_clearance,
                                "clearance_reserve_m": max(reserve, args.sweep_body_radius + 0.1),
                                "step_m": angled_step,
                                "sweep_clear_after_turn": fresh_sweep_clear,
                            })
                            if angled_step > 0.0 and fresh_sweep_clear:
                                trial["executed"] = take_action("forward", angled_step)
                                motion_checks[-1]["angled_recovery_trials"] = angle_trials
                                if not trial["executed"]:
                                    return finish_move(False, True)
                                angled_moved = True
                                break
                        motion_checks[-1]["angled_recovery_trials"] = angle_trials
                    if angled_moved:
                        continue
                    # A front-depth gate can reject every forward route even
                    # when one measured side sector is clear. In multiview
                    # mode, allow one lateral escape only if it moves toward
                    # the same grounded waypoint and passes the independent
                    # full-body swept-volume test.
                    if is_exploration and args.multiview_observation:
                        side_clearance = _side_clearance_profile_m(current["raw"], radius_m=args.sweep_body_radius,
                                                     half_height_m=args.horizontal_body_half_height)
                        # Keep the main exploration reserve for forward travel.
                        # A side step is limited to the available local route
                        # progress and independently passes the full-body sweep.
                        lateral_reserve = max(reserve, args.sweep_body_radius + 0.1)
                        lateral = _lateral_escape_choice(
                            yaw_now(),
                            (waypoint[0] - pose[0], waypoint[1] - pose[1]),
                            side_clearance,
                            requested_step_m=min(1.0, step),
                            reserve_m=lateral_reserve,
                            allow_detour=True,
                        )
                        motion_checks[-1]["lateral_recovery_clearance_profile_m"] = side_clearance
                        motion_checks[-1]["lateral_recovery_clearance_reserve_m"] = lateral_reserve
                        motion_checks[-1]["lateral_recovery_available"] = lateral is not None
                        if lateral is not None:
                            lateral_sweep_clear = local_space.forward_sweep_clear(
                                current["pose"], lateral["side_yaw_rad"], lateral["step_m"],
                                clearance_m=args.sweep_body_radius,
                            )
                            motion_checks[-1].update({
                                "lateral_recovery_clearance_profile_m": side_clearance,
                                "lateral_recovery_action": lateral["action"],
                                "lateral_recovery_step_m": lateral["step_m"],
                                "lateral_recovery_alignment": lateral["waypoint_alignment"],
                                "lateral_recovery_sweep_clear": lateral_sweep_clear,
                            })
                            if lateral_sweep_clear:
                                moved = take_action(lateral["action"], lateral["step_m"])
                                motion_checks[-1]["lateral_recovery_executed"] = moved
                                motion_checks[-1]["lateral_recovery_collision"] = bool(
                                    info.get("collision")
                                )
                                return finish_move(False, not moved)
                        else:
                            motion_checks[-1]["lateral_recovery_reason"] = (
                                "no_side_clearance_above_reserve_or_unknown"
                            )
                    return finish_move(False)
                # A route lookup can be unavailable even when the fused local
                # map has enough occupied evidence to reject the immediate
                # swept volume. Apply that check after every heading change in
                # any mode, not only on A* corridors.
                sweep_guard = not args.disable_sweep_guard
                sweep_clear = True
                if sweep_guard:
                    sweep_evidence = local_space.assess_forward_sweep(
                        current["pose"], yaw_now(), executable_step,
                        clearance_m=args.sweep_body_radius,
                    )
                    sweep_clear = sweep_evidence["status"] == "clear"
                    if (not sweep_clear and sweep_evidence["status"] == "unknown"
                            and args.bounded_unknown_probes and not args.success_first_skills):
                        fresh = motion_evidence(
                            current["raw"], "forward", radius_m=args.sweep_body_radius,
                            half_height_m=args.horizontal_body_half_height,
                        )
                        gate = _assess_fresh_horizontal_probe(
                            local_space, current["pose"], yaw_now(), "forward",
                            executable_step, args.sweep_body_radius, fresh["step_m"],
                        )
                        sweep_evidence = gate["evidence"]
                        sweep_clear = gate["allowed"]
                        if sweep_clear:
                            executable_step = gate["step_m"]
                            motion_checks[-1]["bounded_unknown_probe"] = True
                            motion_checks[-1]["executed_step_m"] = executable_step
                            motion_checks[-1]["fresh_depth_evidence"] = fresh
                    motion_checks[-1]["sweep_evidence"] = sweep_evidence
                motion_checks[-1]["sweep_guard"] = sweep_guard
                motion_checks[-1]["sweep_clear"] = sweep_clear
                if sweep_guard and not sweep_clear:
                    motion_checks[-1]["allowed"] = False
                    motion_checks[-1]["blocked_reason"] = "local_sweep_" + sweep_evidence["status"]
                    # In multi-view mode, use one depth-gated lateral step to
                    # leave the blocked corridor before replanning. A turn
                    # alone observes the same occupied cell repeatedly and
                    # produces zero progress. The fallback turn remains for
                    # the single-camera compatibility path.
                    recovered = False
                    sweep_key = f"{decision2.skill}:{decision2.target_id or decision2.region_id or 'unknown'}"
                    sweep_block_counts[sweep_key] = sweep_block_counts.get(sweep_key, 0) + 1
                    motion_checks[-1]["sweep_block_count"] = sweep_block_counts[sweep_key]
                    if args.multiview_observation:
                        side_clearance = _side_clearance_profile_m(current["raw"], radius_m=args.sweep_body_radius,
                                                     half_height_m=args.horizontal_body_half_height)
                        side_options = [
                            (value, action_name)
                            for action_name, value in side_clearance.items()
                            if value is not None and math.isfinite(float(value))
                        ]
                        side_options.sort(reverse=True)
                        if side_options:
                            clearance_side, lateral_action = side_options[0]
                            lateral_step = _clearance_limited_step(
                                clearance_side, min(1.0, executable_step),
                                reserve_m=reserve, max_step_m=1.0,
                            )
                            motion_checks[-1]["lateral_clearance_profile_m"] = side_clearance
                            motion_checks[-1]["lateral_recovery_action"] = lateral_action
                            motion_checks[-1]["lateral_recovery_step_m"] = lateral_step
                            side_yaw = yaw_now() + (
                                -math.pi / 2.0 if lateral_action == "left" else math.pi / 2.0
                            )
                            lateral_sweep_clear = (
                                lateral_step > 0.0
                                and local_space.forward_sweep_clear(
                                    current["pose"], side_yaw, lateral_step,
                                    clearance_m=args.sweep_body_radius,
                                )
                            )
                            motion_checks[-1]["lateral_sweep_clear"] = lateral_sweep_clear
                            if lateral_sweep_clear:
                                recovered = take_action(lateral_action, lateral_step)
                                motion_checks[-1]["sweep_recovery"] = "lateral_reobserve"
                    if not recovered:
                        # A blocked corridor is a reason to change altitude, not
                        # to spend the action budget spinning in place.
                        recovered = vertical_escape()
                        if recovered:
                            motion_checks[-1]["sweep_recovery"] = "vertical_reobserve"
                    if not recovered and sweep_block_counts[sweep_key] <= 1:
                        # Keep one bounded heading refresh for stale map evidence.
                        recovery_turn = "rotr"
                        if not take_action(recovery_turn, 45.0):
                            return finish_move(False, True)
                        motion_checks[-1]["sweep_recovery"] = "reobserve_after_block"
                    elif not recovered:
                        # After one refresh, turn toward the clearer side and
                        # make a full bounded escape step. This is deliberately
                        # checked with the same depth reserve and swept-volume
                        # guard as normal motion, so repeated blocks produce
                        # spatial coverage instead of another idle rotation.
                        side_clearance = _side_clearance_profile_m(current["raw"], radius_m=args.sweep_body_radius,
                                                     half_height_m=args.horizontal_body_half_height)
                        escape_options = [
                            (float(value), action_name)
                            for action_name, value in side_clearance.items()
                            if value is not None and math.isfinite(float(value))
                        ]
                        escape_options.sort(reverse=True)
                        if escape_options:
                            _, escape_action = escape_options[0]
                            escape_turn = "rotl" if escape_action == "left" else "rotr"
                            if take_action(escape_turn, 90.0):
                                escape_clearance = _directional_clearance(_front_clearance_profile_m(
                                    current["raw"], radius_m=args.sweep_body_radius,
                                    half_height_m=args.horizontal_body_half_height))
                                escape_step = _clearance_limited_step(
                                    escape_clearance, 1.0,
                                    reserve_m=reserve, max_step_m=1.0,
                                )
                                escape_sweep_clear = (
                                    escape_step > 0.0
                                    and local_space.forward_sweep_clear(
                                        current["pose"], yaw_now(), escape_step,
                                        clearance_m=args.sweep_body_radius,
                                    )
                                )
                                motion_checks[-1]["escape_turn"] = escape_turn
                                motion_checks[-1]["escape_step_m"] = escape_step
                                motion_checks[-1]["escape_sweep_clear"] = escape_sweep_clear
                                if escape_sweep_clear:
                                    recovered = take_action("forward", escape_step)
                        motion_checks[-1]["sweep_recovery"] = (
                            "heading_escape_forward" if recovered else "blocked_waypoint_switch"
                        )
                    return finish_move(False, bool(info.get("collision")))
                if not take_action("forward", executable_step):
                    motion_checks[-1]["collision_after_action"] = bool(info.get("collision"))
                    return finish_move(False, True)
            pose = current["pose"]
            arrival_threshold = _arrival_threshold(decision2.skill, standoff)
            return finish_move(
                math.hypot(waypoint[0] - pose[0], waypoint[1] - pose[1]) <= arrival_threshold
            )

        vertical_probed_targets: set[str] = set()

        def vertical_probe(target_id: str, decision_parameters: Mapping[str, Any]) -> dict[str, Any]:
            """Probe both sides of the current altitude after visual confirmation.

            ConceptGraph localizes the visible surface of a tall/hanging object,
            while AerialDojo's success reference can be at its anchor.  A short,
            depth-gated sweep in both NED vertical directions tests that hidden
            extent without using the evaluator's goal pose.
            """
            if args.vertical_search_skill:
                return {"attempted": False, "reason": "vertical_search_skill_enabled", "actions": []}
            target_key = str(target_id)
            if target_key in vertical_probed_targets:
                return {"attempted": False, "reason": "already_probed", "actions": []}
            vertical_probed_targets.add(target_key)
            step_m = min(
                args.vertical_max_step,
                max(0.1, float(decision_parameters.get("vertical_probe_step_m", 0.25))),
            )
            moves_per_direction = _bounded_vertical_moves(
                decision_parameters.get("vertical_probe_moves", 8),
                args.vertical_probe_moves,
            )
            trace: list[dict[str, Any]] = []
            # Success takes precedence once a target has been independently
            # confirmed.  Keep a smaller reserve for this bounded probe than
            # for routine navigation; the depth gate still rejects unknown or
            # sub-0.25 m clearance, and every increment is re-observed.
            probe_reserve_m = min(args.vertical_clearance_reserve, 0.5)
            # Ascend first (decreasing NED z), then descend through the start
            # altitude.  This is symmetric and does not assume where the
            # object's reference anchor lies along its visible extent.
            # Descend first because benchmark pairs commonly start below a
            # high target (NED z becomes less negative); the opposite sweep
            # remains available when the target is above the birth altitude.
            for action_name in ("ascend", "descend"):
                for _ in range(moves_per_direction):
                    if len(actions) >= args.max_actions or bool(info.get("done")):
                        return {"attempted": True, "reason": "action_budget", "actions": trace}
                    clearance = _vertical_clearance_m(current["raw"])
                    executable = _clearance_limited_step(
                        clearance,
                        step_m,
                        reserve_m=probe_reserve_m,
                        max_step_m=args.vertical_max_step,
                    )
                    motion_checks.append({
                        "skill": "confirm_target",
                        "target_id": target_key,
                        "vertical_probe": True,
                        "vertical_probe_action": action_name,
                        "clearance_m": clearance,
                        "requested_step_m": step_m,
                        "executed_step_m": executable,
                        "clearance_reserve_m": probe_reserve_m,
                        "allowed": executable > 0.0,
                        "blocked_reason": None if executable > 0.0 else "vertical_probe_clearance_gate",
                    })
                    if executable <= 0.0:
                        return {"attempted": True, "reason": "clearance_blocked", "actions": trace}
                    before_z = float(current["pose"][2])
                    if not take_action(action_name, executable):
                        trace.append({
                            "action": action_name,
                            "step_m": executable,
                            "z_before": before_z,
                            "z_after": float(current["pose"][2]),
                            "success": bool(info.get("success")),
                            "collision": bool(info.get("collision")),
                        })
                        if bool(info.get("success")) or bool(info.get("within_success_radius")):
                            return {"attempted": True, "reason": "simulator_success", "actions": trace}
                        return {"attempted": True, "reason": "terminated", "actions": trace}
                    trace.append({
                        "action": action_name,
                        "step_m": executable,
                        "z_before": before_z,
                        "z_after": float(current["pose"][2]),
                        "success": bool(info.get("success")),
                        "collision": bool(info.get("collision")),
                    })
                    if bool(info.get("success")) or bool(info.get("within_success_radius")):
                        return {"attempted": True, "reason": "simulator_success", "actions": trace}
            return {"attempted": True, "reason": "no_success", "actions": trace}

        initial_vertical_reacquisition: list[dict[str, Any]] = []

        def reacquire_target_vertically() -> list[dict[str, Any]]:
            """Search a short vertical band when the yaw scan saw no target.

            Paired benchmark tasks can start several metres above/below their
            goal object.  A horizontal scan at the birth altitude then has no
            semantic candidate at all.  Sweep both NED directions with the
            same depth gate used by confirmation, stopping as soon as a
            grounded candidate appears.
            """
            view_now = agent.memory.view(current["graph"], current["pose"], task_text)
            if view_now.target_candidates:
                return []
            trace: list[dict[str, Any]] = []
            step_m = min(args.vertical_max_step, 0.25)
            moves_per_direction = _bounded_vertical_moves(16, args.vertical_probe_moves)
            reacquire_reserve = min(args.vertical_clearance_reserve, 0.5)
            # Descend first because benchmark pairs commonly start below a
            # high target (NED z becomes less negative); the opposite sweep
            # remains available when the target is above the birth altitude.
            for action_name in ("descend", "ascend"):
                for _ in range(moves_per_direction):
                    if len(actions) >= args.max_actions or bool(info.get("done")):
                        return trace
                    clearance = _vertical_clearance_m(current["raw"])
                    executable = _clearance_limited_step(
                        clearance, step_m, reserve_m=reacquire_reserve,
                        max_step_m=args.vertical_max_step,
                    )
                    motion_checks.append({
                        "skill": "initial_scan",
                        "vertical_reacquisition": True,
                        "vertical_probe_action": action_name,
                        "clearance_m": clearance,
                        "requested_step_m": step_m,
                        "executed_step_m": executable,
                        "clearance_reserve_m": reacquire_reserve,
                        "allowed": executable > 0.0,
                        "blocked_reason": None if executable > 0.0 else "vertical_reacquisition_clearance_gate",
                    })
                    if executable <= 0.0:
                        break
                    before_z = float(current["pose"][2])
                    if not take_action(action_name, executable):
                        trace.append({
                            "action": action_name, "step_m": executable,
                            "z_before": before_z, "z_after": float(current["pose"][2]),
                            "collision": bool(info.get("collision")),
                        })
                        return trace
                    trace.append({
                        "action": action_name, "step_m": executable,
                        "z_before": before_z, "z_after": float(current["pose"][2]),
                        "collision": bool(info.get("collision")),
                    })
                    if agent.memory.view(current["graph"], current["pose"], task_text).target_candidates:
                        return trace
            return trace

        if not args.vertical_search_skill:
            initial_vertical_reacquisition = reacquire_target_vertically()

        recovery = RecoveryMonitor()
        vertical_search = VerticalSearch()
        recovery_profile = agent.skills.get("recover_progress")
        vertical_profile = agent.skills.get("search_vertical")
        queued_recovery = None
        queued_vertical = None
        pending_recovery = None

        def observed_targets():
            candidates = agent.memory.view(
                current["graph"], current["pose"], task_text, advance_step=False).target_candidates
            return {item["node_id"] for item in candidates
                    if item["node_id"] not in agent.memory.blocked_targets
                    and _current_target_crop(current, item["node_id"])}

        def semantic_nodes():
            return {node["node_id"]: node for node in current["graph"].get("nodes", [])
                    if node.get("node_id") is not None}

        def available_directions():
            return {check["action"] for check in first_step_checks(
                        args.explore_clearance_reserve, args.first_step_max_m)
                    if check["step_m"] > .10}

        def preview_vertical(trigger, preferred=None):
            reason = "vertical_call_budget"
            choice, checks = None, []
            if vertical_search.calls < vertical_profile.parameters["max_calls"]:
                choice, checks = vertical_search.choose(
                    current["raw"], current["pose"], preferred=preferred, use_up=args.up_camera,
                    max_step_m=args.vertical_max_step, reserve_m=max(.60, args.vertical_clearance_reserve),
                    radius_m=args.sweep_body_radius)
                reason = "executable_vertical_view" if choice else "no_safe_new_vertical_view"
            motion_checks.append({"skill": vertical_profile.skill_id, "allowed": choice is not None,
                                  "vertical_directions": checks, "decision_index": len(decisions),
                                  "trigger": trigger, "reason": reason})
            return choice

        def aux_decision(profile, reason, parent=None):
            return Decision(
                skill=profile.skill_id, target_id=parent.target_id if parent else None,
                region_id=parent.region_id if parent else None, target_position=None,
                region_waypoint=None, parameters=dict(profile.parameters), reason=reason,
                map_step=agent.memory.map_step, skill_version=profile.version,
                planner_diagnostics={"decision_source": "execution_control"},
                navigation_goal_key=parent.navigation_goal_key if parent else None,
                navigation_anchor=parent.navigation_anchor if parent else None,
            )

        def finish_recovery(success, reason, followup_index=None):
            nonlocal pending_recovery
            if pending_recovery is None:
                return
            recovery_decision, outcome = pending_recovery
            collision = bool(info.get("collision"))
            outcome.update(success=success, collision=collision, execution_reason=reason,
                           followup_decision_index=followup_index)
            agent.record_outcome(recovery_decision, success=success, collision=collision,
                                 reward=feedback_reward(outcome_reward(
                                     success, collision, collision_penalty=args.collision_penalty)))
            pending_recovery = None

        def audit_navigation(outcome):
            nonlocal queued_recovery, queued_vertical
            if not (args.progress_recovery_skill or args.vertical_search_skill):
                return
            reason = outcome["execution_reason"]
            followed_actions = action_trace[decisions[-1]["action_count_before"]:]
            moved = math.dist(nav_start, current["pose"])
            new_targets = observed_targets() - nav_targets
            current_crop = bool(decision2.target_id and _current_target_crop(current, decision2.target_id))
            progressed = any(action.get("waypoint_progress_m", 0.) >= .10 for action in followed_actions)
            if pending_recovery is not None:
                prior, _ = pending_recovery
                replacement = prior.navigation_goal_key != decision2.navigation_goal_key
                restored = bool(not info.get("collision") and (
                    new_targets or (progressed and moved >= .10) or
                    (replacement and distance_xy(nav_start, current["pose"]) >= .10)))
                finish_recovery(restored, "progress_restored" if restored else "no_progress_after_replan",
                                followup_index=len(decisions) - 1)
            if info.get("done") or info.get("collision"):
                return
            reached = bool(outcome.get("arrived"))
            verified = outcome.get("task_verification", {}).get("verdict")
            if decision2.skill == "confirm_target":
                reached = verified in {"matches", "mismatch"}
            recovery_needed = recovery.observe(
                reason, reached=reached, moved_m=moved, new_evidence=bool(new_targets))
            if args.progress_recovery_skill and recovery_needed and recovery.attempts < recovery_profile.parameters["max_attempts"]:
                queued_recovery = (decision2, reason)
            if not args.vertical_search_skill:
                return
            if (decision2.skill == "confirm_target" and (not current_crop or reason == "vertical_gap_requires_replan")
                    and reason in {"arrived", "no_connected_route", "execution_corridor_unavailable",
                                   "vertical_gap_blocked", "vertical_gap_requires_replan", "navigation_noop",
                                   "confirmation_viewpoint_unavailable"}
                    and outcome["task_verification"]["verdict"] != "mismatch"):
                candidate = outcome.get("prior_candidate") or {}
                if candidate.get("observations", 0) >= 2 and candidate.get("uncertainty_m", 0.) <= .5:
                    gap = float(candidate["centroid"][2]) - current["pose"][2]
                    if math.isfinite(gap) and abs(gap) >= .30:
                        queued_vertical = (decision2, "descend" if gap > 0 else "ascend")
            elif decision2.skill == "explore_region" and recovery_needed and not observed_targets():
                queued_vertical = (decision2, None)

        planner_termination_reason = None
        for _decision_index in range(args.max_decisions):
            if len(actions) >= args.max_actions or bool(info.get("done")):
                if len(actions) >= args.max_actions and not info.get("done"):
                    planner_termination_reason = "action_budget"
                break
            visual_result = None
            if live_confirmation:
                grounder.refresh(current, len(actions))
                visual_result, can_stop = live_confirmation.update(current, len(actions))
                confirmation_action = ("stop", None) if can_stop else None
                confirmation_reason = "corroborated_visual_stop" if can_stop else None
                clearance = max(.4, args.sweep_body_radius)
                reacquire = None
                if live_confirmation.anchor and not can_stop:
                    confirmation_action, confirmation_reason = live_confirmation.second_view_step(
                        first_step_checks(args.confirm_clearance_reserve), current["pose"], yaw_now(),
                        clearance, visual_result, len(actions))
                if confirmation_action is None and altitude_approach:
                    approach = altitude_approach.propose(
                        visual_result, current["raw"], current["pose"], len(actions),
                        max_step_m=args.vertical_max_step, reserve_m=max(.60, args.vertical_clearance_reserve),
                        radius_m=args.sweep_body_radius, use_up=args.up_camera,
                    )
                    if approach:
                        action, step, record = approach
                        decision2 = aux_decision(agent.skills.get("confirm_target"), "target_altitude_approach")
                        view2 = agent.memory.view(current["graph"], current["pose"], task_text)
                        before = len(actions)
                        decisions.append({**decision2.to_dict(), "action_count_before": before,
                                          "action_sequence": [action]})
                        decision_map_audit.append(_decision_map_snapshot(decision2, view2))
                        progress_tracker.active_key = None
                        take_action(action, step)
                        collision = bool(info.get("collision"))
                        progressed = altitude_approach.record_move(
                            record, current["pose"], executed=len(actions) > before, collision=collision)
                        if progressed:
                            queued_vertical = queued_recovery = None
                            recovery.failures = 0
                        outcomes.append({"skill": "confirm_target", "success": False, "collision": collision,
                                         "arrived": False, "stop_requested": False, "height_progress": progressed,
                                         "execution_reason": "target_altitude_" + record["reason"],
                                         "task_verification": visual_result})
                        continue
                if (confirmation_action is None and args.target_reacquisition and live_confirmation.last_match
                        and live_confirmation.last_match["action_count"] != len(actions)):
                    reacquire = live_confirmation.reacquisition_step(
                        first_step_checks(args.confirm_clearance_reserve), current["pose"], yaw_now(), len(actions), clearance)
                    if reacquire:
                        confirmation_action = reacquire[0]
                        confirmation_reason = "bounded_target_reacquisition"
                if confirmation_action:
                    profile = agent.skills.get("confirm_target")
                    reason = confirmation_reason
                    decision2 = aux_decision(profile, reason, None)
                    view2 = agent.memory.view(current["graph"], current["pose"], task_text)
                    before = len(actions)
                    decisions.append({**decision2.to_dict(), "action_count_before": before,
                                      "action_sequence": [confirmation_action[0]]})
                    decision_map_audit.append(_decision_map_snapshot(decision2, view2))
                    progress_tracker.active_key = None
                    confirmation_envelope = None if can_stop else {
                        "target_center": reacquire[1]["center"] if reacquire else live_confirmation.anchor["center"],
                        "target_standoff_m": max(1., clearance) if reacquire else clearance}
                    take_action(*confirmation_action)
                    acted = len(actions) > before
                    if can_stop and acted:
                        planner_termination_reason = "stop"
                    if reacquire:
                        reacquire[1]["executed"] = acted
                        if not acted:
                            live_confirmation.release_match(before, "action_blocked")
                    if not acted and live_confirmation.anchor:
                        live_confirmation.release_anchor(current["pose"], before, "action_blocked")
                    outcomes.append({"skill": "confirm_target", "execution_reason": reason if acted else "action_blocked",
                                     "success": bool(can_stop and acted), "arrived": False,
                                     "collision": bool(info.get("collision")), "task_success": bool(info.get("success")),
                                     "stop_requested": bool(can_stop and acted),
                                     **({"task_verification": visual_result} if visual_result else {}),
                                     "observed_stop_distance_m": visual_result.get("distance_m") if visual_result else None,
                                     "corroborated_distinct_view": can_stop})
                    if can_stop and acted:
                        break
                    continue
            vertical_choice = None
            vertical_request, queued_vertical = queued_vertical, None
            if queued_recovery is None and vertical_request is not None:
                vertical_choice = preview_vertical("navigation_needs_new_viewpoint", vertical_request[1])
            if queued_recovery is not None:
                parent, trigger = queued_recovery
                queued_recovery = None
                view2 = agent.memory.view(current["graph"], current["pose"], task_text)
                decision2 = aux_decision(recovery_profile, trigger, parent)
                queued_vertical = vertical_request
            elif vertical_choice is not None:
                view2 = agent.memory.view(current["graph"], current["pose"], task_text)
                decision2 = aux_decision(vertical_profile, "navigation_needs_new_viewpoint", vertical_request[0])
            else:
                if grounder:
                    grounder.refresh(current, len(actions))
                    agent.memory.clear_active_region()
                candidates_now = current.get("current_crops", {})
                decision2, view2 = agent.decide(
                    current["graph"], current["pose"], task_text,
                    observation={**current["raw"], "first_step_navigation": args.first_step_skills,
                                 "llm_direction_navigation": bool(grounder),
                                 "success_first_navigation": args.success_first_skills,
                                 "evidence_aware_navigation": args.evidence_aware_skills,
                                 "target_image_reference": current.get("target_image_reference"),
                                 "candidate_evidence": current.get("candidate_evidence", {})},
                    target_filter=lambda candidates, pose: _executable_target_options(
                        [c for c in candidates if not grounder or (c["node_id"] in candidates_now and not (
                            visual_result and visual_result["target_id"] == c["node_id"]
                            and visual_result["verdict"] == "mismatch"))],
                        list(pose), vertical_moves=None if (args.success_first_skills or
                            args.vertical_search_skill) else args.vertical_probe_moves),
                    region_filter=region_options,
                )
                if (args.vertical_search_skill and decision2.skill == "return_or_finish"
                        and (vertical_request is None or vertical_request[1] is not None)):
                    vertical_choice = preview_vertical("horizontal_options_exhausted")
                    if vertical_choice is not None:
                        decision2 = aux_decision(vertical_profile, "horizontal_options_exhausted")
            decisions.append(decision2.to_dict())
            decisions[-1]["action_count_before"] = len(actions)
            confirmation_envelope = None
            decisions[-1]["action_sequence"] = agent.skills.get(decision2.skill).action_sequence
            decision_map_audit.append(_decision_map_snapshot(decision2, view2))
            print(f"[decision {len(decisions)}] skill={decision2.skill} "
                  f"target={decision2.target_id} region={decision2.region_id}", flush=True)
            if decision2.skill == "recover_progress":
                recovery.consume()
                progress_tracker.active_key = None
                if decision2.navigation_goal_key:
                    agent.memory.defer_navigation(decision2.navigation_goal_key, current["pose"],
                                                 "progress_recovery", anchor=decision2.navigation_anchor)
                else:
                    agent.memory.clear_active_target()
                    agent.memory.clear_active_region()
                outcome = {"skill": decision2.skill, "success": False, "collision": False,
                           "actions_executed": 0, "execution_reason": "awaiting_replan",
                           "trigger": decision2.reason, "goal_key": decision2.navigation_goal_key,
                           "decision_index": len(decisions) - 1}
                outcomes.append(outcome)
                pending_recovery = (decision2, outcome)
                continue

            if decision2.skill == "search_vertical":
                progress_tracker.active_key = None
                before = list(current["pose"])
                targets, nodes, directions = observed_targets(), semantic_nodes(), available_directions()
                step, check = vertical_choice
                take_action(check["action"], step)
                executed = len(actions) > decisions[-1]["action_count_before"]
                moved = vertical_search.record_move(before, current["pose"], check["action"])
                if moved and grounder and not info.get("done"):
                    grounder.refresh(current, len(actions))
                new_targets, new_nodes = [], []
                if moved:
                    after_nodes = semantic_nodes()
                    after_targets = observed_targets()
                    new_nodes = _new_vertical_nodes(nodes, after_nodes, frame_local=args.no_graph_memory)
                    new_targets = _new_vertical_nodes(
                        {key: nodes[key] for key in targets},
                        {key: after_nodes[key] for key in after_targets},
                        frame_local=args.no_graph_memory)
                new_directions = sorted(available_directions() - directions) if moved else []
                collision = bool(info.get("collision"))
                targeted = decision2.target_id and not args.no_graph_memory
                usable_evidence = (decision2.target_id in new_targets if targeted else
                                   bool(new_targets or new_nodes or new_directions))
                success = moved and usable_evidence and not collision
                reason = ("collision" if collision else "new_observation_evidence" if success else
                          "action_blocked" if not executed else
                          "no_new_evidence" if moved else "no_vertical_displacement")
                outcomes.append({"skill": decision2.skill, "success": success, "collision": collision,
                                 "execution_reason": reason, "trigger": decision2.reason,
                                 "actions_executed": int(executed), "direction": check["action"],
                                 "z_before": before[2], "z_after": current["pose"][2],
                                 "new_target_crops": new_targets, "new_semantic_nodes": new_nodes,
                                 "new_executable_directions": new_directions})
                agent.record_outcome(decision2, success=success, collision=collision,
                                     reward=feedback_reward(outcome_reward(success, collision,
                                                collision_penalty=args.collision_penalty)))
                if success:
                    recovery.failures = 0
                if moved and not collision:
                    agent.memory.clear_active_region()
                    if not (targeted and decision2.target_id in new_targets):
                        agent.memory.clear_active_target()
                continue

            if decision2.skill == "return_or_finish":
                outcomes.append({
                    "skill": decision2.skill,
                    "success": False,
                    "collision": bool(info.get("collision")),
                    "actions_executed": 0,
                    "execution_reason": "planner_finish",
                    "planner_reason": decision2.reason,
                    "reobserve_attempts": agent.memory.reobserve_attempts,
                    "vertical_attempts": vertical_search.calls,
                })
                planner_termination_reason = "planner_finish"
                break

            if decision2.skill == "inspect_global_graph":
                # This is a zero-motion tool skill. JsonLLMPlanner marks the
                # next planner request to include the full graph; keep the
                # inspection visible in the episode audit.
                agent.record_outcome(
                    decision2, success=True, collision=False,
                    reward=feedback_reward(outcome_reward(True, False)),
                )
                outcomes.append({
                    "skill": decision2.skill,
                    "success": True,
                    "collision": False,
                    "actions_executed": 0,
                    "execution_reason": "global_graph_attached_on_next_decision",
                })
                continue

            if decision2.skill in {"reobserve_scan", "initial_scan"}:
                progress_tracker.active_key = None
                # One bounded heading refresh gives the detector a chance to
                # add target evidence without turning recovery into an
                # unbounded in-place rotation loop.
                scan_success = False
                before = len(actions)
                max_views = max(1, min(2 if decision2.skill == "initial_scan" else 3,
                                       int(decision2.parameters.get("max_views", 2))))
                for _ in range(max_views - 1):
                    if len(actions) >= args.max_actions:
                        break
                    degrees = float(decision2.parameters.get("turn_degrees", 45.0))
                    action = reobserve_turn(degrees) if decision2.skill == "reobserve_scan" else "rotl"
                    scan_success = take_action(action, degrees)
                    if not scan_success:
                        break
                agent.record_outcome(
                    decision2, success=scan_success,
                    collision=bool(info.get("collision")),
                    reward=feedback_reward(outcome_reward(
                        scan_success, bool(info.get("collision")),
                        collision_penalty=args.collision_penalty,
                    )),
                )
                outcomes.append({
                    "skill": decision2.skill,
                    "success": scan_success,
                    "collision": bool(info.get("collision")),
                    "actions_executed": len(actions) - before,
                    "execution_reason": "completed" if scan_success else "simulator_terminated",
                    "reobserve_attempt": agent.memory.reobserve_attempts,
                })
                continue

            nav_start = list(current["pose"])
            nav_targets = observed_targets() if args.progress_recovery_skill or args.vertical_search_skill else set()
            if decision2.skill == "confirm_target" and decision2.target_position:
                prior = next((item for item in view2.target_candidates
                              if item["node_id"] == decision2.target_id), None)
                prior_candidate_ids = {str(item["node_id"]) for item in view2.target_candidates}
                # Success radius requires closing the last few meters, so the
                # default 4 m standoff is too conservative once the target is
                # already validated. Use the bounded approach distance here.
                # Keep the skill schema's requested standoff in the decision
                # audit, but cap the execution distance.  The simulator's
                # success radius is 3 m; a 4 m observation standoff leaves
                # otherwise valid approaches outside that radius.
                requested_standoff = float(
                    decision2.parameters.get("approach_standoff_m", 2.0)
                )
                standoff = _target_standoff(requested_standoff, prior, args.sweep_body_radius)
                if args.success_first_skills:
                    standoff = .9 if prior and prior.get("confidence", 0.) >= .25 else 1.2
                decisions[-1]["execution_parameters"] = {
                    "requested_approach_standoff_m": requested_standoff,
                    "effective_approach_standoff_m": standoff,
                    "localization_uncertainty_m": prior.get("uncertainty_m") if prior else None,
                }
                target_yaw = math.degrees(math.atan2(
                    float(decision2.target_position[1]) - float(current["pose"][1]),
                    float(decision2.target_position[0]) - float(current["pose"][0]),
                ))
                previous_views = (confirmed_target_views.get(decision2.target_id, [])
                                  if args.experimental_skill_control or args.first_step_skills else [])
                viewpoint = None
                if previous_views:
                    viewpoint = pending_confirmation_view.get(decision2.target_id) or select_confirmation_viewpoint(
                        local_space, current["pose"], decision2.target_position, standoff, previous_views,
                    )
                    decisions[-1]["confirmation_viewpoint"] = viewpoint
                    if viewpoint is None:
                        agent.record_outcome(
                            decision2, success=False, task_success=False, confirmation_attempted=False,
                            final_pose=list(current["pose"]), failure_reason="confirmation_viewpoint_unavailable",
                        )
                        outcomes.append({"skill": decision2.skill, "success": False, "collision": False,
                                         "arrived": False, "task_success": False,
                                         "execution_reason": "confirmation_viewpoint_unavailable"})
                        progress_tracker.active_key = None
                        continue
                    if args.first_step_skills:
                        pending_confirmation_view[decision2.target_id] = viewpoint
                    confirmation_envelope = viewpoint
                arrived, stopped, move_reason = move_to(
                    viewpoint["waypoint"] if viewpoint else decision2.target_position,
                    .15 if viewpoint else standoff, max_moves=8,
                )
                if args.first_step_skills and (arrived or move_reason not in {"partial_progress", "escape_progress"}):
                    pending_confirmation_view.pop(decision2.target_id, None)
                if arrived and not stopped:
                    if args.first_step_skills:
                        if grounder:
                            grounder.refresh(current, len(actions))
                        turn = _confirmation_look(current, decision2.target_id, current["pose"],
                                                  yaw_now(), decision2.target_position)
                        if turn:
                            look_once(decision2.navigation_goal_key, turn, "observe_target")
                            stopped = bool(info.get("done"))
                            if grounder and not stopped:
                                grounder.refresh(current, len(actions))
                        # Record unsuccessful observations too: retry from a different position.
                        confirmed_target_views.setdefault(decision2.target_id, []).append(list(current["pose"]))
                        turns = []
                    elif args.experimental_skill_control:
                        if not orient_toward(decision2.target_position):
                            stopped = True
                        turns = [("rotl" if turn < 0 else "rotr", abs(turn))
                                 for turn in confirmation_turns(decision2.parameters.get("confirmation_views", 2))]
                    else:
                        side = 1.0 if (target_yaw - yaw_now() + 180.0) % 360.0 >= 180.0 else -1.0
                        turns = [("rotl", side * 45.)] if int(decision2.parameters.get("confirmation_views", 2)) > 0 else []
                    for action_name, turn_degrees in turns:
                        if stopped or not take_action(action_name, turn_degrees):
                            stopped = True
                            break
                if progress_tracker.stall_reason and not info.get("done"):
                    arrived, stopped, move_reason = False, False, progress_tracker.stall_reason
                updated_view = agent.memory.view(current["graph"], current["pose"], task_text)
                updated = next((item for item in updated_view.target_candidates
                                if item["node_id"] == decision2.target_id), None)
                evidence = _fresh_target_evidence(
                    prior, updated_view.target_candidates, prior_candidate_ids,
                    arrived=arrived and not stopped,
                )
                if args.first_step_skills:
                    crop = _current_target_crop(current, decision2.target_id)
                    evidence = {"found": bool(arrived and not stopped and crop), "node_id": decision2.target_id,
                                "reason": "current_node_crop" if crop else "no_current_node_crop",
                                "stage": "post_view" if arrived else "pre_arrival"}
                verification = {"verdict": "uncertain", "reason": "not arrived or not redetected", "requests": 0}
                if live_confirmation:
                    verification = live_confirmation.verify(current) or verification
                elif arrived and not stopped and evidence["found"]:
                    observed_id = str(evidence.get("node_id", decision2.target_id))
                    verification_evidence = dict(
                        current.get("candidate_evidence", {}).get(observed_id) or {}
                    )
                    if current.get("target_image_reference") is not None:
                        verification_evidence["target_reference_image"] = current["target_image_reference"]
                    verification = target_verifier.verify(
                        task_text, observed_id,
                        verification_evidence,
                    )
                confirmed = bool(
                    verification["verdict"] == "matches"
                    and arrived and not stopped and evidence["found"]
                    and (not live_confirmation or verification.get("target_id") == decision2.target_id)
                    and (updated is None or float(updated["confidence"]) >= agent.memory.target_confidence)
                )
                observed_distance = (math.dist(current["pose"], updated["centroid"])
                                     if confirmed and updated and updated["node_id"] == decision2.target_id else None)
                stop_requested = bool(not live_confirmation and args.active_stop and observed_distance is not None
                                      and observed_distance <= 3.0 and not info.get("done")
                                      and len(actions) < args.max_actions)
                if stop_requested:
                    take_action("stop")
                probe = {"attempted": False, "reason": "not_needed", "actions": []}
                if confirmed and not args.active_stop and not bool(info.get("success")) and decision2.target_id:
                    if not args.first_step_skills:
                        confirmed_target_views.setdefault(decision2.target_id, []).append(list(current["pose"]))
                    probe = vertical_probe(decision2.target_id, decision2.parameters)
                collision = bool(info.get("collision"))
                agent.record_outcome(decision2, success=confirmed, collision=collision,
                                     reward=feedback_reward(outcome_reward(
                                         confirmed, collision,
                                         collision_penalty=args.collision_penalty,
                                     )),
                                     # A visual confirmation and simulator
                                     # success are distinct.  Keep the node as
                                     # the active approach target until the
                                     # environment reports its geometric
                                     # success radius.
                                     task_success=bool(info.get("success")),
                                     confirmation_attempted=bool(arrived and not stopped),
                                     final_pose=list(current["pose"]),
                                     failure_reason=(move_reason if not confirmed else None)
                                     or (evidence.get("reason") if not confirmed else None),)
                if verification["verdict"] == "mismatch" and (
                        not live_confirmation or verification.get("target_id") == decision2.target_id):
                    if args.evidence_aware_skills and prior:
                        agent.memory.exclude_instance(prior)
                    else:
                        agent.memory.block_target(decision2.target_id, "visual_task_mismatch")
                outcomes.append({"skill": decision2.skill, "success": confirmed,
                                 "collision": collision, "arrived": arrived,
                                 "execution_reason": move_reason,
                                 "task_success": bool(info.get("success")),
                                 "semantic_match": confirmed,
                                 "observed_stop_distance_m": observed_distance,
                                 "stop_requested": stop_requested,
                                 "confirmation_viewpoint": viewpoint,
                                 "vertical_probe": probe,
                                 "evidence": evidence,
                                 "task_verification": verification,
                                 "prior_candidate": dict(prior) if prior else None,
                                 "post_candidate_count": len(updated_view.target_candidates)})
                audit_navigation(outcomes[-1])

            elif decision2.skill == "explore_region" and decision2.region_waypoint:
                radius = min(float(decision2.parameters.get("arrival_radius_m", 0.75)), 0.75)
                selected_region = next((item for item in view2.regions
                                        if item["region_id"] == decision2.region_id), {})
                if args.first_step_skills:
                    radius = .15
                if args.execution_aware_skills:
                    radius = exploration_standoff(radius, selected_region)
                if args.success_first_skills:
                    radius = .25
                descent_target = next((item for item in view2.target_candidates
                                       if item["node_id"] in selected_region.get("node_ids", [])), None)
                descended = False
                if grounded_descent_count < args.grounded_descent_moves:
                    proposal = grounded_descent(
                        current["raw"], current["pose"], descent_target,
                        reserve_m=args.vertical_clearance_reserve,
                        radius_m=args.sweep_body_radius, max_step_m=args.vertical_max_step)
                    if proposal is not None:
                        progress_tracker.active_key = None
                        grounded_descent_count += 1
                        motion_checks.append({"skill": decision2.skill, "region_id": decision2.region_id,
                            "execution_mode": "grounded_down_depth_descent", "allowed": True, **proposal})
                        continued = take_action(proposal["action"], proposal["step_m"])
                        descended = True
                        agent.memory.clear_active_region()
                        agent.memory.clear_active_target()
                        outcomes.append({"skill": decision2.skill, "success": False, "arrived": False,
                            "collision": bool(info.get("collision")), "execution_reason": "altitude_replan" if continued else "simulator_terminated",
                            "grounded_descent": proposal})
                if descended:
                    audit_navigation(outcomes[-1])
                    continue
                arrived, stopped, move_reason = move_to(
                    decision2.region_waypoint, radius, max_moves=8
                )
                if (arrived and not stopped
                        and selected_region.get("semantic_anchor_reached") is False):
                    # A progressive endpoint is a route segment, not a visit
                    # to the semantic region. Continue toward its fixed anchor.
                    arrived, move_reason = False, ("navigation_noop" if args.first_step_skills and
                        len(actions) == decisions[-1]["action_count_before"] else "partial_progress")
                success = bool(arrived and not stopped and not info.get("collision"))
                collision = bool(info.get("collision"))
                agent.record_outcome(decision2, success=success, collision=collision,
                                     reward=feedback_reward(outcome_reward(
                                         success, collision,
                                         collision_penalty=args.collision_penalty,
                                     )),
                                     final_pose=list(current["pose"]),
                                     failure_reason=None if success else move_reason)
                outcomes.append({"skill": decision2.skill, "success": success,
                                 "collision": collision, "arrived": arrived,
                                 "execution_reason": move_reason})
                audit_navigation(outcomes[-1])

            else:
                # No executor is defined for unknown/invalid skill state.
                outcomes.append({"skill": decision2.skill, "success": False,
                                 "collision": False, "reason": "no_executable_waypoint"})
                planner_termination_reason = "invalid_skill"
                break
        else:
            planner_termination_reason = "decision_budget"

        finish_recovery(False, "episode_ended_before_navigation_resumed")
        for index, recorded in enumerate(decisions):
            after = decisions[index + 1]["action_count_before"] if index + 1 < len(decisions) else len(actions)
            recorded["actions_executed"] = after - recorded["action_count_before"]
        if info is None:
            info = {}
        if not info.get("termination_reason") and planner_termination_reason:
            info = {**info, "termination_reason": planner_termination_reason}
        if view2 is None:
            view2 = agent.memory.view(current["graph"], current["pose"], task_text)

        if args.active_stop:
            evaluated_distances = [initial_eval_distance, info.get("distance_to_goal"),
                                   *(entry.get("distance_to_goal") for entry in action_trace)]
            info["oracle_success"] = any(value is not None and float(value) <= 3.0
                                         for value in evaluated_distances)

        result = {
            "task_id": str(task.get("episode_id", task.get("task_id", ""))),
            "map_name": task.get("map_name"), "task": task_text,
            "planner_calls": len(decisions), "decision_budget": args.max_decisions,
            "agent_termination_reason": planner_termination_reason,
            "decisions": decisions,
            "decision_map_audit": decision_map_audit,
            "observation_audit": observation_audit,
            **({"llm_grounding_audit": grounder.audit} if grounder else {}),
            **({"llm_confirmation_audit": live_confirmation.audit} if live_confirmation else {}),
            **({"second_view_audit": live_confirmation.second_view_audit} if live_confirmation else {}),
            **({"target_reacquisition_audit": live_confirmation.reacquisition_audit}
               if live_confirmation and args.target_reacquisition else {}),
            **({"target_altitude_approach_audit": altitude_approach.audit} if altitude_approach else {}),
            **({"pilot_run_configuration": pilot_run_configuration} if pilot_run_configuration is not None else {}),
            "actions": actions, "action_count": len(actions),
            "action_trace": action_trace,
            "node_count": len(current["graph"].get("nodes", [])),
            "target_candidate_count": len(view2.target_candidates),
            "region_count": len(view2.regions), "final_pose": current["pose"],
            "simulator_feedback": _jsonable_info(info),
            "evaluation": {
                "task_success": bool(info.get("success", False)),
                "oracle_success_ever": bool(info.get("oracle_success", False)),
                "currently_within_success_radius": bool(info.get("within_success_radius", False)),
                "collision": bool(info.get("collision", False)),
                "termination_reason": str(info.get("termination_reason", "")),
            },
            "skill_outcomes": outcomes,
            "motion_feedback": dict(agent.memory.motion_feedback),
            "motion_checks": motion_checks,
            "local_waypoint_plans": local_waypoint_plans,
            "initial_vertical_reacquisition": initial_vertical_reacquisition,
            "local_free_space": local_space.summary(current["pose"]),
            "elapsed_seconds": round(time.monotonic() - started, 3),
            "motion_policy": {
                "target_image_matching": bool(target_matcher),
                "target_image_path": str(target_image_path) if target_image_path else None,
                "llm_target_reference_enabled": target_image_reference is not None,
                "target_image_sha256": sha256_file(target_image_path) if target_image_path else None,
                "confirm_max_forward_step_m": args.confirm_max_forward_step,
                "weak_confirm_max_forward_step_m": args.weak_confirm_max_forward_step,
                "explore_max_forward_step_m": 1.0,
                "explore_clearance_reserve_m": args.explore_clearance_reserve,
                "confirm_clearance_reserve_m": args.confirm_clearance_reserve,
                "vertical_clearance_reserve_m": args.vertical_clearance_reserve,
                "vertical_max_step_m": args.vertical_max_step,
                "max_exploration_distance_m": args.max_exploration_distance,
                "min_confirm_observations": args.min_confirm_observations,
                "single_view_confirm_confidence": args.single_view_confirm_confidence,
                "vertical_probe_moves": args.vertical_probe_moves,
                "max_reobservations": args.max_reobservations,
                "horizontal_depth_gate_enabled": not args.disable_horizontal_depth_gate,
                "sweep_guard_enabled": not args.disable_sweep_guard,
                "no_graph_memory": args.no_graph_memory,
                **({"egocentric_graph": True} if args.egocentric_graph else {}),
                **({"layered_grid": True} if args.layered_grid else {}),
                "local_map_resolution_m": args.local_map_resolution,
                "local_map_max_range_m": args.local_map_max_range,
                "local_map_body_radius_m": args.local_map_body_radius,
                "effective_route_body_radius_m": local_space.body_radius_m,
                "execution_aware_skills": args.execution_aware_skills,
                "first_step_skills": args.first_step_skills,
                **({"first_step_max_m": args.first_step_max_m} if args.first_step_max_m != .25 else {}),
                "vertical_search_skill": args.vertical_search_skill,
                **({"target_altitude_approach": True} if altitude_approach else {}),
                "progress_recovery_skill": args.progress_recovery_skill,
                "success_first_skills": args.success_first_skills,
                "bounded_unknown_probes": args.bounded_unknown_probes,
                "evidence_aware_skills": args.evidence_aware_skills,
                "semantic_camera_count": ((5 if args.up_camera else 4) if grounder else
                                          5 if args.evidence_aware_skills else 4 if args.success_first_skills else 3),
                "independent_crop_embeddings": crop_encoder is not None,
                "collision_rate_limit": .40 if args.success_first_skills else None,
                "real_up_camera": args.up_camera,
                "reactive_horizontal_reserve_m": .75 if args.success_first_skills else None,
                "reactive_vertical_reserve_m": .60 if args.success_first_skills else None,
                "unknown_space_policy": ("bounded_fresh_depth_motion_map_advisory" if args.success_first_skills else
                                          "bounded_fresh_depth_unknown_probes" if args.bounded_unknown_probes else
                                          "require_observed_free_sweep"),
                "grounded_descent_moves": args.grounded_descent_moves,
                "grounded_descent_executed": grounded_descent_count,
                "max_consecutive_idle_skills": 2 if args.execution_aware_skills or args.success_first_skills else None,
                "navigation_revision": ("llm_visual_grounding" if grounder else
                                        "first_step_distinct_views" if args.first_step_skills else
                                        "five_view_instance_evidence_v10" if args.evidence_aware_skills else
                                        "success_first_3d_exploration_v9" if args.success_first_skills else
                                        "executable_route_skills_v8" if args.execution_aware_skills else
                                        "bounded_skills_distinct_views_v7" if args.experimental_skill_control
                                        else "calibrated_rig_safe_start_v6"),
                "experimental_skill_control": args.experimental_skill_control,
                "max_actions_per_navigation_goal": progress_tracker.max_goal_actions,
                "max_consecutive_unproductive_skills": progress_tracker.max_unproductive_skills,
                "camera_offsets_body": camera_offsets_body(current["raw"]).tolist(),
                "sweep_coverage_required": not (args.success_first_skills or args.bounded_unknown_probes),
                "sweep_body_radius_m": args.sweep_body_radius,
                "horizontal_body_half_height_m": args.horizontal_body_half_height,
                "local_map_max_snap_m": args.local_map_max_snap,
                "local_map_max_path_m": args.local_map_max_path,
            },
            "run_configuration": {
                "task_file": str(args.task_file.resolve()),
                "task_file_sha256": sha256_file(args.task_file),
                "model_config": str(args.model_config.resolve()),
                "model_config_sha256": sha256_file(args.model_config),
                "manifest_sha256": args.manifest_sha256,
                "action_budget_per_episode": args.max_actions,
                "max_decisions": args.max_decisions,
                "planner_mode": "rgbd_skill_selection",
                "collision_penalty": args.collision_penalty,
                "online_action_reward": {
                    "waypoint_progress_weight": 1.0,
                    "action_cost": 0.01,
                    "signed_progress": True,
                    "collision_penalty": args.collision_penalty,
                    "feedback_enabled": reward_feedback_enabled,
                    "source": "signed distance change to fixed observed goal anchor; no evaluator coordinates",
                },
                "server_port": args.server_port,
                "gpu_id": args.gpu_id,
                "sim_connect_timeout": args.sim_connect_timeout,
                "reuse_existing_scenes": args.reuse_existing_scenes,
                "device": args.device,
                "target_image_matching": bool(args.use_target_image and not grounder),
                **({"llm_visual_grounding": True} if grounder else {}),
                "first_step_skills": args.first_step_skills,
                "vertical_search_skill": args.vertical_search_skill,
                "progress_recovery_skill": args.progress_recovery_skill,
                "adaptive_bootstrap_scan": args.adaptive_bootstrap_scan,
                "target_image_root": str(args.target_image_root.resolve()),
                "target_clip_root": str(args.target_clip_root.resolve()),
                "target_image_path": str(target_image_path) if target_image_path else None,
                **provenance,
                "confirm_max_forward_step_m": args.confirm_max_forward_step,
                "weak_confirm_max_forward_step_m": args.weak_confirm_max_forward_step,
                "explore_clearance_reserve_m": args.explore_clearance_reserve,
                "confirm_clearance_reserve_m": args.confirm_clearance_reserve,
                "vertical_clearance_reserve_m": args.vertical_clearance_reserve,
                "vertical_max_step_m": args.vertical_max_step,
                "max_exploration_distance_m": args.max_exploration_distance,
                "min_confirm_observations": args.min_confirm_observations,
                "single_view_confirm_confidence": args.single_view_confirm_confidence,
                "local_map_resolution_m": args.local_map_resolution,
                "local_map_max_range_m": args.local_map_max_range,
                "local_map_body_radius_m": args.local_map_body_radius,
                "sweep_body_radius_m": args.sweep_body_radius,
                "horizontal_body_half_height_m": args.horizontal_body_half_height,
                "local_map_max_snap_m": args.local_map_max_snap,
                "local_map_max_path_m": args.local_map_max_path,
                "diagnostic_oracle_candidate": bool(args.diagnostic_oracle_candidate),
                "multiview_observation": bool(args.multiview_observation),
                "up_camera": args.up_camera,
                "active_stop": args.active_stop,
                "multiview_detection": bool(args.multiview_detection),
                "vertical_probe_moves_override": args.vertical_probe_moves,
                "max_reobservations": args.max_reobservations,
                "horizontal_depth_gate_enabled": not args.disable_horizontal_depth_gate,
                "sweep_guard_enabled": not args.disable_sweep_guard,
            },
            "execution_scope": (
                "diagnostic oracle-candidate upper bound; evaluator goal is injected"
                if args.diagnostic_oracle_candidate else
                "bounded navigation skills with reobservation and replanning"
            ),
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (Exception, KeyboardInterrupt) as exc:
        # Interrupted attempts are saved outside episode_*.json so they cannot
        # enter completed-navigation metrics. Each retry keeps its own snapshot.
        interrupted_dir = args.output.parent / "_interrupted"
        interrupted_dir.mkdir(parents=True, exist_ok=True)
        interrupted_path = interrupted_dir / f"{args.output.stem}.{time.time_ns()}.json"
        interrupted = {
            "status": "interrupted", "completed": False,
            "task_id": str(task.get("episode_id", task.get("task_id", ""))),
            "error_type": type(exc).__name__, "message": request_client._safe(exc),
            "action_count": len(actions), "actions": actions, "action_trace": action_trace,
            "decisions": decisions, "skill_outcomes": outcomes, "motion_checks": motion_checks,
            "decision_map_audit": decision_map_audit, "observation_audit": observation_audit,
            **({"llm_grounding_audit": grounder.audit} if grounder else {}),
            **({"llm_confirmation_audit": live_confirmation.audit} if live_confirmation else {}),
            **({"second_view_audit": live_confirmation.second_view_audit} if live_confirmation else {}),
            **({"target_reacquisition_audit": live_confirmation.reacquisition_audit}
               if live_confirmation and args.target_reacquisition else {}),
            **({"target_altitude_approach_audit": altitude_approach.audit} if altitude_approach else {}),
            "local_waypoint_plans": local_waypoint_plans,
            "final_pose": (current or {}).get("pose"),
            "motion_feedback": agent.memory.motion_feedback,
            "request_diagnostics": request_client.last_diagnostics,
            "elapsed_seconds": round(time.monotonic() - started, 3),
        }
        interrupted_path.write_text(json.dumps(interrupted, ensure_ascii=False, indent=2) + "\n")
        agent.memory.save(interrupted_path.with_suffix(".memory.json"))
        print(f"Interrupted attempt saved: {interrupted_path}", flush=True)
        raise
    finally:
        # Keep the simulator server and its shared UE scene manager running.
        env.close(close_scenes=False)


if __name__ == "__main__":
    main()
