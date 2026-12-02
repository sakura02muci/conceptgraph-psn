import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cgpsn import Decision
from cgpsn.navigation_skills import TargetAltitudeApproach, VerticalSearch
from scripts import run_sim_smoke as runner


def test_vertical_search_requires_measured_direction_and_new_altitude():
    search = VerticalSearch()
    clear = np.full((64, 64), 4.)
    shallow = np.full((64, 64), .4)
    start = [0., 0., 0.]
    option, _ = search.choose({"depth": [clear] * 3}, start)
    assert option is None
    search = VerticalSearch()
    option, _ = search.choose({"depth": [clear] * 3 + [shallow, clear]}, start, use_up=True)
    step, evidence = option
    assert evidence["action"] == "ascend"
    after = [0., 0., -step]
    assert search.record_move(start, after, "ascend")
    option, _ = search.choose({"depth": [clear] * 5}, after, preferred="descend", use_up=True)
    assert option is None


def test_vertical_preview_leaves_unselected_and_blocked_directions_retryable():
    search = VerticalSearch()
    clear = np.full((64, 64), 4.)
    shallow = np.full((64, 64), .4)
    pose = [0., 0., 0.]
    blocked = {"depth": [clear] * 3 + [shallow, clear]}
    choice, _ = search.choose(blocked, pose, use_up=True)
    assert choice[1]["action"] == "ascend"
    assert search.calls == 0 and not search.attempted
    assert not search.record_move(pose, pose, "ascend")

    choice, checks = search.choose({"depth": [clear] * 5}, pose, use_up=True)
    assert choice[1]["action"] == "descend"
    assert checks[0]["reason"] == "direction_already_attempted_here"
    assert search.calls == 1


@pytest.mark.parametrize("blocked_by", ["missing_up_camera", "unmeasured_depth", "inconsistent_center", "mismatch"])
def test_target_altitude_approach_requires_consistent_match_and_directional_depth(blocked_by):
    approach = TargetAltitudeApproach()
    depth = np.full((64, 64), 65.535 if blocked_by == "unmeasured_depth" else 5.)
    raw = {"depth": [depth] * 4}
    options = dict(max_step_m=.25, reserve_m=1.75, radius_m=.65, use_up=False)
    center = [0., 0., -4.35 if blocked_by == "missing_up_camera" else 4.35]
    match = {"verdict": "matches", "measured_center": center, "action_count": 0}
    assert approach.propose(match, raw, [0., 0., 0.], 0, **options) is None
    assert approach.propose(match, raw, [0., 0., 0.], 0, **options) is None
    match["action_count"] = 1
    if blocked_by == "inconsistent_center":
        match["measured_center"] = [1.5, 0., center[2]]
    if blocked_by == "mismatch":
        match["verdict"] = "mismatch"
    assert approach.propose(match, raw, [.25, 0., 0.], 1, **options) is None
    if blocked_by == "mismatch":
        assert approach.previous is None
    else:
        assert approach.audit[-1]["reason"] == {
            "missing_up_camera": "up_camera_unavailable",
            "unmeasured_depth": "insufficient_measured_vertical_coverage",
            "inconsistent_center": "needs_two_consistent_views",
        }[blocked_by]


@pytest.fixture
def episode(monkeypatch, tmp_path):
    def run(flags, *, budget=10, force_noop=False, verification=None,
            exhaust_scans_first=False, down_depth=5.):
        path = tmp_path / "episode.json"
        task = tmp_path / "task.json"
        task.write_text(json.dumps([{"episode_id": "test", "description": "find bin"}]))
        provenance = tmp_path / "provenance.json"
        provenance.write_text(json.dumps({"scene_config_path": str(task),
                                         "scene_config_sha256": runner.sha256_file(task)}))
        monkeypatch.setattr(sys, "argv", ["run_sim_smoke.py", "--tuned-policy", "--task-file", str(task),
            "--model-config", str(task), "--provenance-json", str(provenance),
            "--output", str(path), "--first-step-skills", "--bounded-unknown-probes",
            "--adaptive-bootstrap-scan", "--max-actions", str(budget), "--max-decisions", "5",
            "--multiview-observation", *flags])

        class StubEnv:
            def __init__(self, **kwargs):
                self.pose = [0., 0., 0.]
                assert kwargs["config"]["terminate_on_success"] == ("--active-stop" not in flags)

            def reset(self, **kwargs):
                return [self.frame()]

            def frame(self):
                return {"state": {"position": list(self.pose), "orientation": [0., 0., 0., 1.]},
                        "depth": [np.full((64, 64), 5.)] * 3 + [np.full((64, 64), down_depth)],
                        "distance_to_goal": 2.5,
                        "within_success_radius": True}

            def step(self, actions, **kwargs):
                if actions == ["stop"]:
                    return [self.frame()], [1.], [True], [{"success": True, "termination_reason": "stop"}]
                step = kwargs["step_sizes"][0]
                if actions == ["descend"]:
                    self.pose[2] += step
                if actions == ["forward"]:
                    self.pose[0] += step
                return [self.frame()], [0.], [False], [{}]

            def close(self, **kwargs):
                pass

        def observe(raw, *args, **kwargs):
            pose = raw["state"]["position"]
            nodes = ([{"node_id": "bin", "label": "bin", "centroid": [1.2, 0., pose[2]],
                       "confidence": .9, "observations": 2}] if pose[2] > .1 or verification else [])
            return {"pose": pose, "raw": raw, "graph": {"nodes": nodes, "edges": []},
                    "candidate_evidence": {"bin": {"image": "crop"}} if nodes else {}}

        def decide(self, graph, pose, text, **kwargs):
            if verification:
                view = self.memory.view(graph, pose, text)
                profile = self.skills.get("confirm_target")
                return Decision("confirm_target", "bin", None, [1.2, 0., 0.], None,
                                dict(profile.parameters), "test", view.map_step, profile.version,
                                navigation_goal_key="target:bin", navigation_anchor=[1.2, 0., 0.]), view
            if force_noop:
                deferred = self.memory.navigation_deferred("region:old", pose)
                rid, waypoint = ("new", [2., 0., 0.]) if deferred else ("old", [0., 0., 0.])
                skill = "explore_region"
            else:
                rid, waypoint, skill = None, None, "return_or_finish"
                if exhaust_scans_first and self.memory.reobserve_attempts < self.memory.max_reobservations:
                    skill = "reobserve_scan"
            view = self.memory.view(graph, pose, text)
            view.regions = [dict(region_id=rid, semantic_anchor_reached=False, waypoint=waypoint,
                                 distance_m=math.dist(pose, waypoint), map_quality=0.,
                                 blocked=False, node_ids=[])] if rid else []
            profile = self.skills.get(skill)
            return Decision(skill, None, rid, None, waypoint, dict(profile.parameters), "test",
                            view.map_step, profile.version, navigation_goal_key=f"region:{rid}" if rid else None,
                            navigation_anchor=waypoint), view

        monkeypatch.setitem(sys.modules, "AerialDojo.env_uav", SimpleNamespace(
            UAVEnvConfig=lambda **kwargs: kwargs, SimpleUAVEnv=StubEnv))
        monkeypatch.setattr(runner, "_llm_client", lambda *a, **kw: SimpleNamespace(
            last_diagnostics={}, _safe=str))
        monkeypatch.setattr(runner, "GroundingDINODetector", lambda **kw: object())
        monkeypatch.setattr(runner, "_observe_into_graph", observe)
        monkeypatch.setattr(runner.ConceptGraphPSNAgent, "decide", decide)
        monkeypatch.setattr(runner.VisualTargetVerifier, "verify", lambda *a, **kw: {
            "verdict": verification, "reason": "test", "requests": 1})
        runner.main()
        return json.loads(path.read_text())
    return run


def test_runner_records_vertical_action_and_new_candidate(episode):
    result = episode(["--vertical-search-skill"], budget=1)
    assert result["actions"] == ["descend"]
    outcome = next(o for o in result["skill_outcomes"] if o["skill"] == "search_vertical")
    assert outcome["success"] and outcome["new_target_crops"] == ["bin"]
    assert math.isclose(outcome["z_after"] - outcome["z_before"], .25)


@pytest.mark.parametrize("frame_local", [False, True])
def test_runner_blocked_vertical_preflight_finishes_after_only_bounded_scans(episode, frame_local):
    flags = ["--vertical-search-skill"]
    if frame_local:
        flags.append("--no-graph-memory")
    result = episode(flags, exhaust_scans_first=True, down_depth=.4)
    assert result["actions"] == ["rotl", "rotl"]
    assert [d["skill"] for d in result["decisions"]] == [
        "initial_scan", "reobserve_scan", "reobserve_scan", "return_or_finish"]
    finish = result["skill_outcomes"][-1]
    assert finish["reobserve_attempts"] == 2
    assert finish["vertical_attempts"] == 0
    assert result["agent_termination_reason"] == "planner_finish"
    preflight = next(check for check in result["motion_checks"] if "vertical_directions" in check)
    assert not preflight["allowed"]
    assert [check["reason"] for check in preflight["vertical_directions"]] == [
        "up_camera_unavailable", "measured_body_corridor_blocked"]


def test_runner_uses_clear_vertical_fallback_after_bounded_scans(episode):
    result = episode(["--vertical-search-skill"], budget=3, exhaust_scans_first=True)
    assert result["actions"] == ["rotl", "rotl", "descend"]
    assert result["skill_outcomes"][-1]["new_target_crops"] == ["bin"]


def test_frame_local_vertical_evidence_matches_objects_when_node_ids_change():
    before = {"node_0": {"label": "bin", "centroid": [0., 0., 0.]}}
    after = {
        "node_0": {"label": "bin", "centroid": [2., 1., 0.]},
        "node_1": {"label": "bin", "centroid": [.1, 0., 0.]},
    }
    assert runner._new_vertical_nodes(before, after, frame_local=True) == ["node_0"]


def test_runner_releases_noop_goal_and_verifies_followup_motion(episode):
    result = episode(["--progress-recovery-skill"], force_noop=True)
    outcomes = result["skill_outcomes"]
    recovery = next(o for o in outcomes if o["skill"] == "recover_progress")
    assert recovery["goal_key"] == "region:old" and recovery["actions_executed"] == 0
    assert recovery["success"] and recovery["execution_reason"] == "progress_restored"
    assert result["decisions"][recovery["followup_decision_index"]]["region_id"] == "new"
    assert "forward" in result["actions"]


@pytest.mark.parametrize("verification, expected_stop", [("matches", True), ("mismatch", False)])
def test_active_stop_uses_visual_verdict_not_simulator_radius(episode, verification, expected_stop):
    result = episode(["--active-stop"], verification=verification)
    assert ("stop" in result["actions"]) == expected_stop
    assert result["evaluation"]["task_success"] == expected_stop
    assert result["evaluation"]["oracle_success_ever"]
