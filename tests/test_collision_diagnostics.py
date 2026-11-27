import json

import numpy as np

from cgpsn.diagnostics import save_collision_snapshot
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap


def test_collision_snapshot_preserves_preimpact_depth_and_occupancy(tmp_path):
    depth = np.full((12, 16), 2., dtype=np.float32)
    raw = {"state": {"position": [1, 2, 3]}, "depth": [depth],
           "rgb": [np.zeros((12, 16, 3), dtype=np.uint8)]}
    local_map = LocalFreeSpaceMap()
    local_map.occupied_hits[(3, 4)] = 2
    local_map.free_hits[(1, 2)] = 3
    local_map.frames_integrated = 4
    local_map.flight_level_m = -3.
    action = {"action": "right", "collision": True,
              "collision_info": {"impact_point": [1, 2, 3]}}
    save_collision_snapshot(tmp_path, raw, action=action, local_space=local_map)
    np.testing.assert_array_equal(np.load(tmp_path / "camera_0_depth.npy"), depth)
    saved = json.loads((tmp_path / "metadata.json").read_text())
    assert saved["state_before"]["position"] == [1, 2, 3]
    assert saved["local_map"]["occupied"][0]["blocks_sweep"]
    assert saved["local_map"]["free"] == [{"cell": [1, 2], "free_hits": 3}]
    assert saved["local_map"]["frames_integrated"] == 4
    assert saved["local_map"]["flight_level_m"] == -3.
    assert saved["action"]["collision_info"] == action["collision_info"]


def test_collision_snapshot_retains_nondefault_camera_rig(tmp_path):
    raw = {"state": {}, "camera_offsets_body": [[0., 0., .08]] * 3 + [[0., 0., 0.]]}
    save_collision_snapshot(tmp_path, raw, action={})
    saved = json.loads((tmp_path / "metadata.json").read_text())
    assert saved["camera_offsets_body"] == raw["camera_offsets_body"]
