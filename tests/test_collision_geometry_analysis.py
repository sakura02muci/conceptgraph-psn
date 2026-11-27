import json

import numpy as np
import pytest

from scripts.analyze_collision_snapshot import analyze, depth_contact_evidence, saved_occupancy_evidence


def test_contact_distinguishes_ray_and_planar_depth():
    evidence = depth_contact_evidence(np.full((101, 101), 3.), [1., .5, 0.])
    assert evidence["status"] == "in_view"
    assert evidence["expected_ray_distance_m"] == pytest.approx(np.sqrt(1.25))
    assert evidence["ray_minus_axial_m"] == pytest.approx(np.sqrt(1.25) - 1.)
    assert evidence["ray_residual_m"] == pytest.approx(3. - np.sqrt(1.25))
    assert all(patch["matching_ray_count"] == 0 for patch in evidence["patches"])


@pytest.mark.parametrize("point,status", [([-1., 0., 0.], "behind_camera"),
                                          ([0., 0., 0.], "behind_camera"),
                                          ([1., 2., 0.], "outside_image")])
def test_invisible_contacts_do_not_sample_depth(point, status):
    evidence = depth_contact_evidence(np.ones((11, 11)), point)
    assert evidence["status"] == status
    assert "measured_ray_distance_m" not in evidence


@pytest.mark.parametrize("value", [np.nan, np.inf, 0., .1, 65., 65.535])
def test_invalid_depth_does_not_become_mismatch_evidence(value):
    evidence = depth_contact_evidence(np.full((11, 11), value), [1., 0., 0.])
    assert evidence["measured_ray_distance_m"] is None
    assert evidence["ray_residual_m"] is None
    assert all(patch["valid_count"] == 0 for patch in evidence["patches"])
    json.dumps(evidence, allow_nan=False)


def test_patches_detect_nearby_matching_sample_and_clip_at_edge():
    depth = np.full((11, 11), 3.)
    depth[5, 4] = 1.
    evidence = depth_contact_evidence(depth, [1., 0., 0.], patch_radii=(0, 2, 32))
    assert evidence["patches"][0]["matching_ray_count"] == 0
    assert evidence["patches"][1]["matching_ray_count"] == 1
    assert evidence["patches"][2]["sample_count"] == 121


def test_saved_occupancy_does_not_treat_missing_evidence_as_free():
    assert saved_occupancy_evidence({}, [0, 0, 0], [0, 0, 0], [1, 0, 0]) == {"available": False}
    metadata = {"local_map": {"resolution_m": .5, "body_radius_m": .65, "occupied": [
        {"cell": [0, 0], "blocks_sweep": False},
        {"cell": [4, 0], "blocks_sweep": True},
    ]}}
    evidence = saved_occupancy_evidence(metadata, [.25, .25, 0], [0, 0, 0], [1, 0, 0])
    assert evidence["nearest_saved_cell_to_impact_m"] == 0.
    assert evidence["nearest_blocking_cell_to_impact_m"] == 2.
    assert evidence["blocking_cells_intersecting_actual_sweep"] == 0


def test_full_snapshot_identifies_root_centered_blind_disk(tmp_path):
    for index in range(3):
        np.save(tmp_path / f"camera_{index}_depth.npy", np.full((16, 16), 3.))
    metadata = {"state_before": {"position": [0, 0, 0], "orientation": [0, 0, 0, 1]},
                "action": {"pose_after": [.2, 0, 0], "collision": True,
                           "collision_info": {"impact_point": [.4, -.1, 0], "object_name": "test"}}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    evidence = analyze(tmp_path)
    assert not evidence["impact_in_any_current_horizontal_view"]
    assert evidence["near_field_coverage"]["impact_inside_blind_disk_xy"]
    assert not evidence["near_field_coverage"]["depth_clearance_certifies_full_body"]


def test_snapshot_analysis_uses_saved_centered_camera_calibration(tmp_path):
    for index in range(3):
        np.save(tmp_path / f"camera_{index}_depth.npy", np.full((16, 16), 3.))
    metadata = {"state_before": {"position": [0, 0, 0], "orientation": [0, 0, 0, 1]},
                "camera_offsets_body": [[0., 0., .08]] * 3 + [[0., 0., 0.]],
                "action": {"pose_after": [.2, 0, 0], "collision": True,
                           "collision_info": {"impact_point": [.4, -.1, 0], "object_name": "test"}}}
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    evidence = analyze(tmp_path)
    assert evidence["impact_in_any_current_horizontal_view"]
    assert evidence["near_field_coverage"]["root_centered_horizontal_blind_disk_radius_m"] == 0.


@pytest.mark.parametrize("point", [[np.nan, 0, 0], [1, 2]])
def test_malformed_contacts_are_rejected(point):
    with pytest.raises(ValueError):
        depth_contact_evidence(np.ones((11, 11)), point)
