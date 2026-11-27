import math

import numpy as np

from cgpsn import ConceptGraphPSNAgent, GlobalMapMemory, JsonLLMPlanner, SkillLibrary
from cgpsn import first_step_navigation
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
from scripts.run_sim_smoke import (_confirmation_look, _current_target_crop, _first_step_regions,
                                   _first_steps, _step_towards)


def test_follow_llm_side_choice_without_route_then_revoke_it_on_new_obstacle():
    local = LocalFreeSpaceMap()
    start = [0., 0., 0.]
    door = dict(region_id='door', labels=['door'], node_ids=[], waypoint=[0., -5., 0.],
                distance_m=5., map_quality=.7, visit_count=0, blocked=False)
    raw = {'depth': [np.full((100, 100), np.nan), np.full((100, 100), 4.)]}

    def options(regions, pose):
        checks = _first_steps(local, pose, 0., raw, .65, .45, 1.25, True)
        return _first_step_regions([door], pose, checks, local, {}, {})

    def choose(payload):
        assert 'Only the indicated body-relative first step' in payload['policy']
        assert any(r['id'] == 'door' and r['first_step_direction'] == 'left'
                   for r in payload['navigation_options']['regions'])
        return '{"skill":"explore_region","region_id":"door","target_id":null,"reason":"inspect door"}'

    memory = GlobalMapMemory()
    memory.mark_scan_complete()
    agent = ConceptGraphPSNAgent(memory, SkillLibrary(), JsonLLMPlanner(choose))
    decision, _ = agent.decide({'nodes': [], 'edges': []}, start, 'find a chair',
                               observation={'first_step_navigation': True}, region_filter=options)
    pose = list(start)
    for _ in range(2):
        checks = _first_steps(local, pose, 0., raw, .65, .45, 1.25, True)
        step = _step_towards(checks, pose, decision.region_waypoint, 0.)
        assert step['action'] == 'left' and step['step_m'] == .25
        pose[1] -= step['step_m']
    local.occupied_hits[local.world_to_cell(pose[:2])] = 5
    assert not options([], pose)
    agent.record_outcome(decision, success=False, final_pose=pose,
                         failure_reason='execution_corridor_unavailable')
    assert memory.active_region_id is None and memory.navigation_deferred('region:door', pose)


def test_missing_and_saturated_depth_yield_no_direction_and_probe_is_optional():
    local = LocalFreeSpaceMap()
    for depth, allow in [([], True), ([np.full((100, 100), 65.535)], True),
                         ([np.full((100, 100), 4.)], False)]:
        checks = _first_steps(local, [0., 0., 0.], 0., {'depth': depth}, .65, .45, 1.25, allow)
        assert not any(c['step_m'] for c in checks)


def test_long_first_steps_require_both_measured_depth_and_free_sweep(monkeypatch):
    local = LocalFreeSpaceMap()
    raw = {'depth': [np.full((100, 100), 4.)]}

    def checks_for_free_length(free_length):
        monkeypatch.setattr(first_step_navigation, 'assess_horizontal_action',
                            lambda *args: {'status': 'clear' if args[-2] <= free_length else 'blocked'})
        return _first_steps(local, [0., 0., 0.], 0., raw, .65, .45, 1.25, True, max_step_m=1.)[0]

    assert checks_for_free_length(1.)['step_m'] == 1.
    assert checks_for_free_length(.5)['step_m'] == .5
    assert checks_for_free_length(.25)['step_m'] == .25
    blocker = {'depth': [np.full((100, 100), 65.535)]}
    assert not _first_steps(local, [0., 0., 0.], 0., blocker, .65, .45, 1.25, True, max_step_m=1.)[0]['step_m']


def test_confirmation_uses_current_same_node_and_never_scans_away_from_visible_target():
    pose, center = [0., 0., 0.], [0., -2., 0.]
    old = {'image': 'prior'}
    other = {'image': 'similar nearby object'}
    obs = {'candidate_evidence': {'target': old}, 'current_crops': {'other': other}}
    assert _current_target_crop(obs, 'target') is None
    assert _confirmation_look(obs, 'target', pose, 0., center) == ('rotl', 90.)
    assert _confirmation_look(obs, 'target', pose, -math.pi/2, center) is None
    obs['current_crops']['target'] = {'image': 'fresh left-camera crop'}
    assert _confirmation_look(obs, 'target', pose, 0., center) is None
