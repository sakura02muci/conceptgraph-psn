"""Behavioral regressions for oscillation, target reselection and signed reward."""

import json
from pathlib import Path

from cgpsn import ConceptGraphPSNAgent, GlobalMapMemory, HeuristicPlanner, SkillLibrary
from cgpsn.progress import NavigationProgress, navigation_reward


def graph():
    return {"nodes": [
        {"node_id": key, "label": "painting", "centroid": xyz,
         "observations": 3, "confidence": .8}
        for key, xyz in (("wrong", [1, 0, 0]), ("other", [4, 3, 0]))
    ]}


def test_repeated_sidestep_loop_stalls_across_changing_lookaheads():
    tracker = NavigationProgress()
    for i in range(8):
        # Changing centroids must not reset the anchor or progress window.
        tracker.begin("target:wrong", [10 + i, 0, 0], [0, i % 2 * .5, 0])
        result = tracker.record([0, (i + 1) % 2 * .5, 0])
        if result["stall_reason"]:
            break
    assert result["stall_reason"] == "navigation_oscillation"
    assert tracker.goals["target:wrong"].anchor == [10, 0, 0]
    assert i < 6


def test_short_detour_then_real_progress_is_allowed():
    tracker = NavigationProgress()
    tracker.begin("region:r", [5, 0, 0], [0, 0, 0])
    for pose in ([0, .5, 0], [0, 1, 0], [1, 1, 0], [2, 1, 0], [3, 1, 0]):
        assert tracker.record(pose)["stall_reason"] is None
    assert tracker.goals["region:r"].best_distance_m < 3


def test_three_escape_skills_force_reselection_without_resetting_on_begin():
    tracker = NavigationProgress(max_unproductive_skills=3)
    for index in range(3):
        tracker.begin("region:r", [10, 0, 0], [0, index * .5, 0])
        tracker.record([0, (index + 1) * .5, 0])
        reason = tracker.finish_skill("escape_progress")
    assert reason == "navigation_recovery_exhausted"


def test_real_progress_resets_escape_streak():
    tracker = NavigationProgress(max_unproductive_skills=3)
    tracker.begin("target:n", [10, 0, 0], [0, 0, 0])
    for reason in ("escape_progress", "escape_progress", "partial_progress", "escape_progress"):
        assert tracker.finish_skill(reason) == reason
    assert tracker.goals["target:n"].unproductive_skills == 1


def test_unproven_goal_budgets_are_disabled_by_default():
    tracker = NavigationProgress()
    tracker.begin("target:n", [100, 0, 0], [0, 0, 0])
    for _ in range(5):
        assert tracker.finish_skill("escape_progress") == "escape_progress"
    for index in range(40):
        assert tracker.record([index + 1, 0, 0])["stall_reason"] is None


def test_spatial_frontier_deferral_is_opt_in():
    memory = GlobalMapMemory()
    memory.defer_navigation("region:frontier_0_0", [0, 0, 0], "navigation_stalled", anchor=[4, 4, 0])
    assert not memory.navigation_deferred("region:frontier_1_0", [0, 0, 0], anchor=[4.5, 4, 0])
    assert memory.navigation_deferred("region:frontier_0_0", [0, 0, 0])


def test_tiny_regular_progress_cannot_extend_a_goal_forever():
    tracker = NavigationProgress(max_goal_actions=8)
    for index in range(8):
        tracker.begin("target:n", [20 + index, 0, 0], [index * .2, 0, 0])
        result = tracker.record([(index + 1) * .2, 0, 0])
    assert result["stall_reason"] == "navigation_goal_budget"
    assert result["goal_actions"] == 8


def test_nearby_frontier_rename_cannot_bypass_cooldown(tmp_path):
    memory = GlobalMapMemory(spatial_navigation_cooldowns=True)
    memory.defer_navigation("region:frontier_0_0", [0, 0, 0], "navigation_recovery_exhausted",
                            anchor=[4, 4, 0])
    assert memory.navigation_deferred("region:frontier_1_0", [0, 0, 0], anchor=[4.5, 4, 0])
    assert not memory.navigation_deferred("region:frontier_8_8", [0, 0, 0], anchor=[8, 8, 0])
    path = tmp_path / "memory.json"
    memory.save(path)
    restored = GlobalMapMemory.load(path)
    assert restored.navigation_deferred("region:frontier_1_0", [0, 0, 0], anchor=[4.5, 4, 0])
    restored.motion_feedback["action_count"] = 20
    assert not restored.navigation_deferred("region:frontier_1_0", [2, 0, 0], anchor=[4.5, 4, 0])


def test_recovery_exhaustion_defers_target_and_approach_alias():
    memory = GlobalMapMemory()
    memory.mark_scan_complete()
    agent = ConceptGraphPSNAgent(memory, SkillLibrary(), HeuristicPlanner())
    decision, _ = agent.decide(graph(), [0, 0, 0], "find painting")
    agent.record_outcome(decision, success=False, task_success=False, confirmation_attempted=False,
                         final_pose=[0, 0, 0], failure_reason="navigation_recovery_exhausted")
    other, view = agent.decide(graph(), [0, 0, 0], "find painting",
                               region_filter=lambda regions, pose: regions)
    assert other.target_id == "other"
    assert all(row["region_id"] != "approach_wrong" for row in view.regions)


def test_turns_and_repeat_confirmations_do_not_reset_action_window():
    tracker = NavigationProgress()
    for _ in range(12):
        tracker.begin("target:n", [1, 0, 0], [0, 0, 0])
        result = tracker.record([0, 0, 0])
    assert result["stall_reason"] == "navigation_stalled"


def test_out_and_back_reward_is_negative():
    tracker = NavigationProgress()
    tracker.begin("target:n", [5, 0, 0], [0, 0, 0])
    outbound = tracker.record([1, 0, 0])["signed_progress_m"]
    inbound = tracker.record([0, 0, 0])["signed_progress_m"]
    assert abs(navigation_reward(outbound) + navigation_reward(inbound) + .02) < 1e-8
    memory = GlobalMapMemory()
    memory.record_motion_feedback(action="left", progress_m=-.5, displacement_m=.5, reward=-.51)
    assert memory.motion_feedback["last_actions"][-1]["progress_m"] == -.5
    assert memory.motion_feedback["translation_m"] == .5


def test_stalled_target_and_approach_alias_defer_and_planner_reselects(tmp_path):
    memory = GlobalMapMemory()
    memory.mark_scan_complete()
    agent = ConceptGraphPSNAgent(memory, SkillLibrary(), HeuristicPlanner())
    decision, _ = agent.decide(graph(), [0, 0, 0], "find painting")
    assert decision.target_id == "wrong"
    agent.record_outcome(decision, success=False, task_success=False,
                         confirmation_attempted=False, final_pose=[0, 0, 0],
                         failure_reason="navigation_oscillation")
    other, view = agent.decide(graph(), [0, 0, 0], "find painting",
                               region_filter=lambda regions, pose: regions)
    assert other.target_id == "other"
    assert all(r["region_id"] != "approach_wrong" for r in view.regions)
    saved = tmp_path / "memory.json"
    memory.save(saved)
    restored = GlobalMapMemory.load(saved)
    restored.motion_feedback["action_count"] = 20
    assert restored.navigation_deferred("target:wrong", [0, 0, 0])
    assert not restored.navigation_deferred("target:wrong", [2, 0, 0])


def test_exhausted_confirmations_do_not_reappear_as_approach_alias():
    memory = GlobalMapMemory()
    memory.mark_scan_complete()
    memory.target_attempts["wrong"] = 6
    memory.active_target_id = "wrong"
    agent = ConceptGraphPSNAgent(memory, SkillLibrary(), HeuristicPlanner())
    decision, view = agent.decide(graph(), [0, 0, 0], "find painting",
                                  region_filter=lambda regions, pose: regions)
    assert decision.target_id == "other"
    assert all(r["region_id"] != "approach_wrong" for r in view.regions)


def test_escape_does_not_erase_prior_failure_but_real_progress_does():
    memory = GlobalMapMemory()
    memory.region_failures["r"] = 1
    memory.region_failure_reasons["r"] = {"execution_failure": 1}
    memory.record_region_failure("r", reason="escape_progress")
    assert memory.region_failures["r"] == 1
    memory.record_region_failure("r", reason="partial_progress")
    assert "r" not in memory.region_failures


def test_visual_rejection_releases_confirmed_target_and_its_approach():
    memory = GlobalMapMemory()
    memory.confirmed_target_id = "wrong"
    memory.active_target_id = "wrong"
    memory.block_target("wrong", "visual_task_mismatch")
    assert memory.confirmed_target_id is None
    assert memory.active_target_id is None
    assert memory.blocked_regions["approach_wrong"] == "visual_task_mismatch"


def test_actual_task45_trace_triggers_exit_before_budget_exhaustion():
    path = Path(__file__).resolve().parents[1] / "experiments/skill_rgbd_geometry_fixed10_20261111/episode_45.json"
    if not path.is_file():
        import pytest
        pytest.skip("historical diagnostic trace is not bundled")
    data = json.loads(path.read_text())
    decision = next(d for d in data["decisions"] if d.get("target_id"))
    tracker = NavigationProgress()
    tracker.begin("target:" + decision["target_id"], decision["target_position"],
                  data["action_trace"][0]["pose_before"])
    for action in data["action_trace"]:
        result = tracker.record(action["pose_after"])
        if result["stall_reason"]:
            break
    assert result["stall_reason"]
    assert action["index"] < 30
