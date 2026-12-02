import json
import math
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from cgpsn.llm_confirmation import LiveTargetConfirmation
from cgpsn.llm_grounding import LLMVisualGrounder, corroborates_stop
from conceptgraphs_uav.graph import ConceptGraphBuilder
from scripts.run_metadata import collect_run_provenance
from scripts import run_sim_smoke as runner


BOX = [390, 390, 610, 610]


def observation(depth, pose=None):
    pose = pose or [0., 0., 0.]
    return {"raw": {"rgb": [np.zeros((64, 64, 3), np.uint8)] * 4, "depth": depth,
                    "state": {"orientation": [0., 0., 0., 1.], "position": pose}},
            "pose": pose, "candidate_evidence": {}, "graph": {"nodes": [], "edges": []}}


def test_left_view_box_is_located_with_depth_and_current_crop_is_not_reused():
    def request(payload):
        assert set(payload["current_views"]) == {"front", "left", "right", "down"}
        assert "distance_to_goal" not in payload
        return json.dumps({"target": {"camera": "left", "box_xyxy": BOX}})

    grounder = LLMVisualGrounder(request, ConceptGraphBuilder(), "find the red sign", "sign")
    valid = np.full((128, 128), 2.)
    obs = observation([valid] * 4)
    obs["raw"]["distance_to_goal"] = 53.0
    grounder.refresh(obs, 1)
    grounder.refresh(obs, 1)
    assert len(grounder.audit) == 1
    crop, = obs["candidate_evidence"].values()
    assert crop["camera_id"] == "left"
    assert crop["measured_center"][1] == pytest.approx(-2.55, abs=.03)
    assert abs(crop["measured_center"][0]) < .25
    obs = observation([valid, np.full_like(valid, 65.535), valid, valid])
    grounder.refresh(obs, 2)
    assert not obs["candidate_evidence"]
    assert grounder.audit[-1]["status"] == "insufficient_target_depth"

    class Verifier:
        def verify(self, task, target_id, evidence):
            assert target_id == "current_crop" and evidence["camera_id"] == "left"
            return {"verdict": "matches"}

    confirmation = LiveTargetConfirmation(Verifier(), "find the red sign")
    result, stop = confirmation.update(obs, 2)
    assert result["verdict"] == "matches" and result["distance_m"] is None
    assert not stop and confirmation.anchor is None
    confirmation.update(obs, 2)
    assert len(confirmation.audit) == 1


def test_stop_corroboration_rejects_static_view_and_inconsistent_location():
    target = [2., 0., 0.]
    hits = [([0., 0., 0.], target)]
    assert not corroborates_stop(hits, [0., 0., 0.], target)
    assert not corroborates_stop(hits, [.75, 0., 0.], target)
    assert not corroborates_stop(hits, [0., 1., 0.], [2., 1., 0.])
    assert corroborates_stop(hits, [0., .8, 0.], [2., .05, 0.])


def test_llm_preflight_does_not_require_detector_assets(monkeypatch, tmp_path):
    root = tmp_path / "repo"
    aerial = tmp_path / "sim"
    for directory, names in ((root / "scripts", ("run_sim_smoke.py", "run_pilot_eval.py", "audit_pilot.py",
                                                 "diagnose_bottlenecks.py", "run_metadata.py")),
                             (aerial / "AerialDojo", ("env_uav.py", "env_utils_uav.py")),
                             (aerial / "AerialDojo/projectairsim_plugin", ("ProjectAirSimSimulatorClientTool.py",)),
                             (aerial / "config/sim_config", ("scene_collision.jsonc",))):
        directory.mkdir(parents=True)
        for name in names:
            (directory / name).touch()
    monkeypatch.delenv("CGPSN_SCENE_CONFIG", raising=False)
    monkeypatch.setenv("CGPSN_GROUNDINGDINO_CHECKPOINT", str(tmp_path / "missing.pth"))
    provenance = collect_run_provenance(root, aerialdojo_root=aerial, use_detector=False)
    assert provenance["visual_grounding_backend"] == "llm"
    assert "detector_checkpoint_sha256" not in provenance


@pytest.mark.parametrize("distinct_view, altitude_approach", [(False, False), (True, False), (False, True)])
def test_runner_explores_and_verifies_with_llm_only(monkeypatch, tmp_path, distinct_view, altitude_approach):
    task = tmp_path / "task.json"
    task.write_text(json.dumps([{"episode_id": "test", "category": "sign", "description": "find the red sign"}]))
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"scene_config_path": str(task), "scene_config_sha256": runner.sha256_file(task),
                                      "pilot_run_configuration": {"llm_visual_grounding": True}}))
    output = tmp_path / "episode.json"
    extra_flags = ["--target-altitude-approach", "--vertical-search-skill"] if altitude_approach else []
    monkeypatch.setattr(sys, "argv", ["run_sim_smoke.py", "--tuned-policy", "--task-file", str(task), "--model-config", str(task),
        "--provenance-json", str(provenance), "--output", str(output), "--first-step-skills",
        "--bounded-unknown-probes", "--adaptive-bootstrap-scan", "--max-actions", "10",
        "--max-decisions", "9" if distinct_view or altitude_approach else "2",
        "--multiview-observation", "--active-stop", "--llm-visual-grounding", *extra_flags])

    class Env:
        def __init__(self, tasks, config):
            self.pose = [0., 0., 0.]
            self.steps = 0
            assert not config["terminate_on_success"]
            model.env = self

        def target_box(self):
            # First seen after exploration. Render a stationary target through the front camera.
            if not self.steps:
                return None
            if not hasattr(self, "target"):
                self.target = [2.05, self.pose[1], .08]
            x = self.target[0] - self.pose[0] - .55
            y = self.target[1] - self.pose[1]
            box_center = 500 + 500 * y / x
            return [box_center - 85, 405, box_center + 85, 595]

        def frame(self):
            depth = [np.full((128, 128), 4.) for _ in range(4)]
            box = self.target_box()
            if box:
                x1, y1, x2, y2 = [round(v * .128) for v in box]
                depth[0][y1:y2, x1:x2] = np.hypot(self.target[0] - self.pose[0] - .55,
                                                   self.target[1] - self.pose[1])
            raw = observation(depth, list(self.pose))["raw"]
            return {**raw, "distance_to_goal": 2.5, "within_success_radius": True, "step": self.steps}

        def reset(self, **kwargs):
            return [self.frame()]

        def step(self, actions, **kwargs):
            if actions == ["stop"]:
                assert distinct_view
                return [self.frame()], [1.], [True], [{"success": True, "termination_reason": "stop"}]
            dx, dy, dz = {"left": (0., -1., 0.), "right": (0., 1., 0.), "front": (1., 0., 0.),
                          "back": (-1., 0., 0.), "descend": (0., 0., 1.)}[actions[0]]
            length = kwargs["step_sizes"][0]
            self.pose[0] += dx * length
            self.pose[1] += dy * length
            self.pose[2] += dz * length
            self.steps += 1
            return [self.frame()], [0.], [False], [{}]

        def close(self, **kwargs):
            pass

    class Model:
        last_diagnostics = {}

        def __init__(self):
            self.ground_calls = 0
            self.verifies = 0

        def __call__(self, payload):
            kind = payload["kind"]
            if kind == "llm_visual_grounding":
                self.ground_calls += 1
                box = self.env.target_box()
                return json.dumps({"target": {"camera": "front", "box_xyxy": box} if box else None})
            if kind == "conceptgraph_target_verification":
                self.verifies += 1
                assert payload["evidence"]["context_image"]
                return json.dumps({"target_id": payload["target_id"], "verdict": "matches", "reason": "red sign"})
            if payload["allowed_target_ids"] and not altitude_approach:
                return json.dumps({"skill": "confirm_target", "target_id": payload["allowed_target_ids"][0]})
            regions = payload["navigation_options"]["regions"]
            assert all(r["navigation_kind"] == "local_direction" for r in regions)
            return json.dumps({"skill": "explore_region", "region_id": next(
                r["id"] for r in regions if r["first_step_direction"] == "left")})

    def unexpected(*args, **kwargs):
        pytest.fail("A legacy recognition path was invoked")

    model = Model()
    monkeypatch.setitem(sys.modules, "AerialDojo.env_uav", SimpleNamespace(
        UAVEnvConfig=lambda **kwargs: kwargs, SimpleUAVEnv=Env))
    monkeypatch.setattr(runner, "_llm_client", lambda *a, **kw: model)
    monkeypatch.setattr(runner, "GroundingDINODetector", unexpected)
    monkeypatch.setattr(runner, "TargetImageMatcher", unexpected)
    monkeypatch.setattr(runner, "_observe_into_graph", unexpected)
    if altitude_approach:
        def verify_altitude(self, current, action_count):
            center = [0., 0., 4.35]
            return {"verdict": "matches", "measured_center": center, "action_count": action_count}, False

        monkeypatch.setattr(LiveTargetConfirmation, "update", verify_altitude)
    runner.main()
    result = json.loads(output.read_text())
    if altitude_approach:
        records = [entry for entry in result["target_altitude_approach_audit"] if entry.get("executed")]
        assert len(records) >= 6
        assert result["final_pose"][2] == pytest.approx(.25 * len(records))
        assert all(entry["reason"] == "height_progress" for entry in records)
        assert "stop" not in result["actions"]
        return
    audits = result["llm_confirmation_audit"]
    assert model.verifies == len(audits)
    assert result["llm_grounding_audit"][0]["status"] == "no_target"
    first = audits[0]
    assert first["verdict"] == "matches" and first["started_anchor"]
    assert not first.get("corroborated_distinct_view")
    outcome = next(o for o in result["skill_outcomes"] if o["skill"] == "confirm_target")
    assert outcome["execution_reason"] == "bounded_second_view"
    assert not outcome["arrived"] and not outcome["stop_requested"]
    assert result["evaluation"]["oracle_success_ever"]
    assert result["evaluation"]["task_success"] == distinct_view
    assert (result["actions"][-1] == "stop") == distinct_view
    if distinct_view:
        assert audits[-1]["corroborated_distinct_view"]
        assert audits[-1]["anchor_action"] == first["action_count"]
    assert result["pilot_run_configuration"]["llm_visual_grounding"]


def test_adaptive_down_recovers_lost_target_and_keeps_request_audit():
    valid = np.full((128, 128), 2.)
    sent = []

    def request(payload):
        sent.append(list(payload['current_views']))
        camera = 'left' if len(sent) == 1 else ('down' if 'down' in sent[-1] else None)
        return json.dumps({'target': {'camera': camera, 'box_xyxy': BOX} if camera else None})

    grounder = LLMVisualGrounder(request, ConceptGraphBuilder(), 'find the red sign', 'sign', adaptive_down=True)
    grounder.refresh(observation([valid] * 4), 0)
    obs = observation([valid] * 4)
    grounder.refresh(obs, 1)
    grounder.refresh(obs, 1)
    assert sent == [['front', 'left', 'right']] * 2 + [['front', 'left', 'right', 'down']]
    assert obs['llm_visual_crop']['camera_id'] == 'down'
    assert grounder.audit[-1]['status'] == 'grounded'
    first, fallback = grounder.audit[-1]['camera_requests']
    assert first['status'] == 'no_target' and fallback['trigger'] == 'candidate_lost'


def test_adaptive_down_keeps_primary_crop_if_no_localized_fallback():
    valid = np.full((128, 128), 2.)
    invalid = np.full_like(valid, 65.535)

    def request(payload):
        if 'down' in payload['current_views']:
            return '{"target":null}'
        return json.dumps({'target': {'camera': 'front', 'box_xyxy': BOX}})

    obs = observation([invalid, valid, valid, valid])
    grounder = LLMVisualGrounder(request, ConceptGraphBuilder(), 'find the box', 'Box', adaptive_down=True)
    grounder.last_down = 0  # The low-target fallback need not wait for the periodic retry.
    grounder.refresh(obs, 1)
    assert obs['llm_visual_crop']['camera_id'] == 'front'
    assert grounder.audit[-1]['status'] == 'insufficient_target_depth'
    assert grounder.audit[-1]['camera_requests'][1]['trigger'] == 'low_target'


def test_target_reacquisition_bounds_motion_and_requires_fresh_stop_evidence():
    class Verifier:
        def verify(self, task, target_id, evidence):
            return {'verdict': 'matches'}

    def obs(step, center, pose=(0., 0., 0.)):
        frame = {'pose': pose}
        if center is not None:
            frame['llm_visual_crop'] = dict(image='crop', context_image='context', step=step, camera_id='front',
                                            bbox_xyxy=BOX, measured_center=center)
        return frame

    live = LiveTargetConfirmation(Verifier(), 'find the sign', reacquisition=True)
    assert live.update(obs(0, [4., 0., 0.]), 0)[1] is False
    assert live.update(obs(1, None), 1) == (None, False)
    checks = [dict(action='forward', step_m=.25, heading=0.)]
    assert live.reacquisition_step(checks, (0., 0., 0.), 0., 1, .4)[0] == ('forward', .25)
    assert live.reacquisition_step(checks, (0., 0., 0.), 0., 1, .4) is None
    assert live.reacquisition_step(checks, (.25, 0., 0.), 0., 2, .4)[0] == ('forward', .25)
    assert live.reacquisition_step(checks, (.50, 0., 0.), 0., 3, .4) is None
    assert live.update(obs(5, None), 5) == (None, False)
    assert live.last_match is None and live.reacquisition_audit[-1]['reason'] == 'expired'
    assert live.update(obs(6, [2., 0., 0.]), 6)[1] is False
    assert live.update(obs(7, None, (0., 1., 0.)), 7) == (None, False)
    assert live.reacquisition_step(checks, (0., 0., 0.), 0., 7, .4) is None  # no blind approach inside 3 m
    assert live.update(obs(8, [2., 0., 0.], (0., 1., 0.)), 8)[1] is True


def test_second_view_reacquires_briefly_and_requires_a_fresh_localized_match():
    live = LiveTargetConfirmation(None, "find the sign")
    center = [2., 0., 0.]
    origin = [0., 0., 0.]
    match = {"verdict": "matches", "distance_m": 2., "measured_center": center}
    live.update({"pose": origin, "llm_visual_crop": {"image": "crop"},
                 "llm_visual_verification": match}, 0)
    result, stop = live.update({"pose": origin}, 1)
    assert not stop and live.second_view_audit[-1]["reason"] == "missing_crop"
    action, reason = live.second_view_step([], origin, .5, .4, result, 1)
    assert action[0] == "rotl" and reason == "bounded_second_view_reacquisition"
    assert live.anchor["start"] == 0
    moved = [0., .75, 0.]
    unknown_depth = {"verdict": "matches", "distance_m": None, "measured_center": None}
    assert not live.update({"pose": moved, "llm_visual_crop": {"image": "crop"},
                            "llm_visual_verification": unknown_depth}, 2)[1]
    assert live.second_view_audit[-1]["reason"] == "missing_depth"
    fresh = {"verdict": "matches", "distance_m": math.dist(moved, center), "measured_center": center}
    assert live.update({"pose": moved, "llm_visual_crop": {"image": "crop"},
                        "llm_visual_verification": fresh}, 3)[1]


def test_second_view_retry_requires_distinct_pose_and_is_bounded():
    live = LiveTargetConfirmation(None, "find the sign")
    center = [2., 0., 0.]

    def update(step, pose):
        frame = {"pose": pose, "llm_visual_crop": {"image": "crop"},
                 "llm_visual_verification": {"verdict": "matches", "measured_center": center,
                                             "distance_m": math.dist(pose, center)}}
        return live.update(frame, step)

    update(0, [0., 0., 0.])
    assert live.second_view_step([], [0., 0., 0.], 0., .4, None, 0) == (None, None)
    assert live.anchor is None and live.second_view_audit[-1]["reason"] == "no_safe_second_view"
    update(1, [.25, 0., 0.])
    assert live.anchor is None
    update(2, [.5, 0., 0.])
    assert live.anchor["start"] == 2 and live.second_view_audit[-1]["retry"]
    for step, yaw in ((3, .5), (4, 0.)):
        checks = [{"action": "right", "step_m": .25, "heading": math.pi / 2}]
        assert live.second_view_step(checks, [.5, 0., 0.], yaw, .4, None, step)[0]
    assert live.second_view_step(checks, [.5, 0., 0.], 0., .4, None, 5) == (None, None)
    update(6, [1.25, 0., 0.])
    assert live.anchor is None
