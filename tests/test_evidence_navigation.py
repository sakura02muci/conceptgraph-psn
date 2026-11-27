import json
from types import SimpleNamespace

import numpy as np

from cgpsn.map_memory import GlobalMapMemory
from cgpsn.planner import JsonLLMPlanner
from cgpsn.target_evidence import TargetEvidenceMemory, diverse_candidates
from cgpsn.verification import VisualTargetVerifier
from conceptgraphs_uav.graph import ConceptGraphBuilder, ConceptNode, SceneGraph
from scripts.run_sim_smoke import _observe_into_graph
from scripts import run_fixed10_comparison as fixed


def node(key, xyz, confidence=.8, step=0, observations=3):
    return {"node_id": key, "label": "barrel", "centroid": xyz,
            "confidence": confidence, "last_seen_step": step, "observations": observations}


def test_up_only_detection_is_projected_above_vehicle_and_sent_to_planner():
    image = np.full((32, 32, 3), 80, dtype=np.uint8)
    up = np.full((32, 32, 3), 150, dtype=np.uint8)
    box = [6., 6., 26., 26.]
    detection = SimpleNamespace(bbox_xyxy=box, label="barrel", confidence=.8,
                                phrase="barrel", to_dict=lambda: {"bbox_xyxy": box})
    detector = SimpleNamespace(detect=lambda rgb, **kw: [detection] if rgb[0, 0, 0] == 150 else [])
    raw = {"state": {"position": [0., 0., -2.], "orientation": [0., 0., 0., 1.]},
           "rgb": [image] * 4 + [up], "depth": [np.full((32, 32), 3.)] * 5,
           "up_camera_offset_m": .4}
    current = _observe_into_graph(raw, detector, ConceptGraphBuilder(), "barrel", 0,
                                 multiview_detection=True, vertical_detection=True, evidence_aware=True)
    observed = current["graph"]["nodes"][0]
    assert observed["centroid"][2] < -4.
    assert current["candidate_evidence"][observed["node_id"]]["camera_id"] == "4"
    requests = []
    planner = JsonLLMPlanner(lambda p: (requests.append(p) or json.dumps({"skill": "confirm_target", "target_id": observed["node_id"]})))
    planner.set_observation({**raw, "evidence_aware_navigation": True,
                             "candidate_evidence": current["candidate_evidence"]})
    view = GlobalMapMemory().view(current["graph"], [0, 0, -2], "barrel")
    planner.choose("barrel", view)
    assert requests[0]["camera_order"] == ["front", "left", "right", "down", "up"]
    assert len(requests[0]["current_rgb"]) == 5
    assert requests[0]["candidate_visual_evidence"][0]["context_image"]


def test_fifth_camera_does_not_change_legacy_detection_policy():
    calls = []
    raw = {"state": {"position": [0., 0., 0.], "orientation": [0., 0., 0., 1.]},
           "rgb": [np.zeros((16, 16, 3), dtype=np.uint8)] * 5,
           "depth": [np.ones((16, 16))] * 5}
    _observe_into_graph(raw, SimpleNamespace(detect=lambda *a, **k: (calls.append(1) or [])),
                        ConceptGraphBuilder(), "barrel", 0, vertical_detection=True)
    assert len(calls) == 4


def test_heading_change_retains_recent_crop_but_never_beyond_window():
    memory = TargetEvidenceMemory(max_age_actions=8)
    memory.update({"n": {"image": "crop"}}, 1, [0, 0, 0])
    retained = memory.update({}, 4, [0, 0, -1])["n"]
    assert retained["age_actions"] == 3 and retained["observed_pose"] == [0, 0, 0]
    assert retained["current_view"] is False
    assert memory.update({}, 10, [0, 0, -1]) == {}


def test_current_view_overwrites_crop_and_refreshes_age():
    memory = TargetEvidenceMemory()
    memory.update({"n": {"image": "old"}}, 0, [0, 0, 0])
    fresh = memory.update({"n": {"image": "new"}}, 6, [1, 0, 0])["n"]
    assert fresh["image"] == "new" and fresh["age_actions"] == 0 and fresh["current_view"]


def test_v9_frontier_aliases_share_cooldown_and_height_changes_count(tmp_path):
    memory = GlobalMapMemory(spatial_navigation_cooldowns=True, evidence_aware=True)
    memory.defer_navigation("region:active_frontier_0_0_0", [0, 0, 0], "navigation_stalled", [4, 4, 0])
    assert memory.navigation_deferred("region:active_frontier_1_0_0", [0, 0, 0], [4.5, 4, 0])
    assert not memory.navigation_deferred("region:active_frontier_1_0_2", [0, 0, 0], [4, 4, -3])
    memory.motion_feedback["action_count"] = 12
    assert not memory.navigation_deferred("region:active_frontier_1_0_0", [0, 0, -2], [4.5, 4, 0])
    memory.save(tmp_path / "memory.json")
    assert GlobalMapMemory.load(tmp_path / "memory.json").evidence_aware


def test_stale_single_view_is_not_repeatedly_pursued():
    memory = GlobalMapMemory(evidence_aware=True)
    memory.motion_feedback["action_count"] = 20
    graph = {"nodes": [node("old", [2, 0, 0], observations=1),
                       node("fresh", [3, 0, 0], step=19), node("stable_old", [4, 0, 0])]}
    candidates = memory.view(graph, [0, 0, 0], "barrel").target_candidates
    assert {c["node_id"] for c in candidates} == {"fresh", "stable_old"}
    assert next(c for c in candidates if c["node_id"] == "stable_old")["confirmation_ready"] is False


def test_spatial_height_diversity_exposes_lower_confidence_distinct_instance():
    candidates = [dict(node(str(i), [3 + i * .02, 0, 0]), semantic_overlap=1) for i in range(20)]
    candidates.append(dict(node("high", [3, 0, -4], confidence=.4), semantic_overlap=1))
    shortlist = diverse_candidates(candidates, [0, 0, 0], {}, limit=16)
    assert "high" in [c["node_id"] for c in shortlist]
    assert len(shortlist) == 16


def test_planner_allows_distinct_candidate_after_legacy_top_eight():
    candidates = [node(str(i), [3 + i * .03, 0, 0]) for i in range(12)]
    candidates.append(node("high", [3, 0, -4], confidence=.4))
    requests = []
    planner = JsonLLMPlanner(lambda p: (requests.append(p) or '{"skill":"confirm_target","target_id":"high"}'))
    planner.set_observation({"evidence_aware_navigation": True})
    result = planner.choose("barrel", GlobalMapMemory().view({"nodes": candidates}, [0, 0, 0], "barrel"))
    assert result["target_id"] == "high"
    assert "high" in requests[0]["allowed_target_ids"]
    assert planner.last_diagnostics["target_shortlist"]


def test_adjacent_nonintersecting_objects_do_not_merge_but_same_object_does():
    graph = SceneGraph()
    graph.evidence_aware = True
    def detected(key, x):
        return ConceptNode(key, "barrel", "", [x, 0, 0], [x-.25, -.25, -.25], [x+.25, .25, .25],
                           visual_embedding=[1., 0.])
    assert graph.add_or_update_node(detected("a", 0.)) == "a"
    assert graph.add_or_update_node(detected("b", 2.)) == "b"
    assert graph.add_or_update_node(detected("a2", .1)) == "a"


def test_rejected_instance_does_not_return_under_new_id_but_other_floor_remains(tmp_path):
    memory = GlobalMapMemory(evidence_aware=True)
    memory.exclude_instance(node("old", [2, 0, 0]))
    graph = {"nodes": [node("renamed", [2.1, 0, 0]), node("other_floor", [2, 0, -3])]}
    memory.save(tmp_path / "memory.json")
    restored = GlobalMapMemory.load(tmp_path / "memory.json")
    assert [c["node_id"] for c in restored.view(graph, [0, 0, 0], "barrel").target_candidates] == ["other_floor"]


def test_verifier_rejects_expired_crop_without_model_call():
    verifier = VisualTargetVerifier(lambda p: (_ for _ in ()).throw(AssertionError("expired evidence")))
    assert verifier.verify("barrel", "n", {"image": "crop", "age_actions": 9})["requests"] == 0


def test_v10_evaluation_is_full_v9_v10_pair_and_incomplete_never_passes(tmp_path):
    tasks = fixed.load_cohort()["task_ids"]
    jobs = fixed.make_jobs(tasks, "v10")
    assert len(jobs) == 20
    assert {job["variant"] for job in jobs} == {"v9", "v10"}
    fixed.write_report(tmp_path, {"candidate": "v10", "status": "running", "task_ids": tasks, "jobs": jobs})
    report = fixed.load(tmp_path / "analysis.json")
    assert report["groups"]["v9"]["selected"] == 10
    assert not report["complete_fixed10_comparison"]
    assert not report["success_first_assessment"]["success_improved"]
