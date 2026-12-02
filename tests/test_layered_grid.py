import base64
import hashlib
import json

import numpy as np

from cgpsn.layered_grid import LayeredGrid
from cgpsn.map_memory import GlobalMapMemory
from cgpsn.planner import JsonLLMPlanner, RetryingPlanner
from psn_uav.model_client import multimodal_content


def test_layer_revisit_and_audited_multimodal_graph(tmp_path):
    grid = LayeredGrid(tmp_path, resolution_m=.5)
    depths = [np.full((32, 32), 3., dtype=np.float32)]
    for pose in ([0., 0., 0.], [1., 0., -.5], [0., 1., 0.]):
        grid.integrate(depths, pose, 0., None)
    assert grid.layers[0].frames_integrated == 2
    assert grid.layers[-1].frames_integrated == 1
    assert grid.layers[0].visited == {(0, 0), (0, 2)}
    view = GlobalMapMemory().view({"nodes": [
        {"node_id": "chair1", "label": "chair", "centroid": [2., 0., -.5],
         "confidence": .9, "observations": 4, "metadata": {"step": 2}},
    ], "edges": []}, pose, "find chair")
    payloads = []
    def request(payload):
        payloads.append(payload)
        return {"skill": "inspect_global_graph" if len(payloads) == 1 else "reobserve_scan"}
    primary = JsonLLMPlanner(request, egocentric_graph=True, layered_grid=grid)
    primary.set_observation({"state": {"orientation": [0, 0, 0, 1]}})
    planner = RetryingPlanner(primary)
    planner.choose("find chair", view)
    planner.choose("find chair", view)
    assert "navigation_map" not in payloads[0]
    audit = planner.last_diagnostics["grid_view"]
    source = tmp_path / audit["image"]
    assert hashlib.sha256(source.read_bytes()).hexdigest() == audit["sha256"]
    parts = multimodal_content(payloads[-1])
    assert any(p.get("image_url", {}).get("url") ==
               "data:image/png;base64," + base64.b64encode(source.read_bytes()).decode() for p in parts)
    legend = json.loads(source.with_suffix(".json").read_text())
    assert legend["ned_z_m"] == [0., -.5]
    assert legend["allowed_target_ids"] == payloads[-1]["allowed_target_ids"]
    assert planner.last_diagnostics["graph_spatial_frame"] == "uav_heading"
