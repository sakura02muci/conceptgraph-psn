import io
import json
from urllib.error import HTTPError

import pytest

from cgpsn.planner import JsonLLMPlanner, RetryingPlanner
from cgpsn.verification import VisualTargetVerifier
from psn_uav.model_client import ModelClientConfig, ModelRequestError, OpenAICompatibleClient


def test_repeated_detection_without_a_crop_cannot_confirm_task():
    def forbidden(payload):
        raise AssertionError("missing evidence must not invoke the model")
    result = VisualTargetVerifier(forbidden).verify("red striped vase", "n", None)
    assert result["verdict"] == "uncertain"
    assert result["requests"] == 0


def test_verifier_checks_attributes_and_retries_invalid_id():
    payloads = []
    replies = iter([
        '{"target_id":"invented","verdict":"matches"}',
        '{"target_id":"n","verdict":"mismatch","reason":"The object is blue."}',
    ])
    def request(payload):
        payloads.append(dict(payload))
        return next(replies)
    evidence = {"image": {"encoding": "base64", "mime_type": "image/jpeg", "data": "test"},
                "camera_id": "1", "step": 8}
    result = VisualTargetVerifier(request).verify("red striped vase", "n", evidence)
    assert result["verdict"] == "mismatch"
    assert result["requests"] == 2
    assert payloads[0]["task"] == "red striped vase"
    assert "previous_validation_error" in payloads[1]


@pytest.mark.parametrize("status", [401, 402, 403, 404])
def test_permanent_error_is_not_multiplied_by_planner_retries(status):
    calls = []
    def opener(request, **kwargs):
        calls.append(request)
        raise HTTPError(request.full_url, status, "Denied", {},
                        io.BytesIO(b'{"code":"SUBSCRIPTION_NOT_FOUND"}'))
    config = ModelClientConfig("https://example.test", "test", max_retries=5, retry_backoff_s=0)
    client = OpenAICompatibleClient(config, opener=opener)
    from cgpsn.map_memory import MapView
    planner = RetryingPlanner(JsonLLMPlanner(client), retry_backoff_s=0)
    with pytest.raises(ModelRequestError) as error:
        planner.choose("find vase", MapView((0, 0, 0), [], [], []))
    assert not error.value.retryable
    assert len(calls) == 1


def test_exhausted_transient_error_has_one_transport_budget():
    calls = []
    def opener(request, **kwargs):
        calls.append(request)
        raise HTTPError(request.full_url, 502, "Unavailable", {}, io.BytesIO(b"upstream"))
    config = ModelClientConfig("https://example.test", "test", max_retries=2, retry_backoff_s=0)
    client = OpenAICompatibleClient(config, opener=opener)
    from cgpsn.map_memory import MapView
    with pytest.raises(ModelRequestError) as error:
        RetryingPlanner(JsonLLMPlanner(client), retry_backoff_s=0).choose(
            "task", MapView((0, 0, 0), [], [], []))
    assert error.value.retryable
    assert len(calls) == 3


def test_current_detection_crop_is_bound_to_its_graph_id_in_planner_payload():
    import numpy as np
    from types import SimpleNamespace
    from cgpsn.map_memory import GlobalMapMemory
    from conceptgraphs_uav.graph import ConceptGraphBuilder
    from scripts.run_sim_smoke import _observe_into_graph

    box = [3., 3., 28., 21.]
    detection = SimpleNamespace(bbox_xyxy=box, label="painting", confidence=.8,
                                phrase="painting", to_dict=lambda: {"bbox_xyxy": box})
    detector = SimpleNamespace(detect=lambda *a, **k: [detection])
    raw = {"state": {"position": [0., 0., 0.], "orientation": [0., 0., 0., 1.]},
           "rgb": [np.full((24, 32, 3), 120, dtype=np.uint8)],
           "depth": [np.full((24, 32), 2., dtype=np.float32)], "step": 7}
    current = _observe_into_graph(raw, detector, ConceptGraphBuilder(), "painting", 7)
    node_id = current["graph"]["nodes"][0]["node_id"]
    crop = current["candidate_evidence"][node_id]
    assert crop["camera_id"] == "0"
    assert crop["step"] == 7
    assert crop["image"]["mime_type"] == "image/jpeg"
    memory = GlobalMapMemory()
    memory.mark_scan_complete()
    view = memory.view(current["graph"], [0, 0, 0], "painting")
    requests = []
    planner = JsonLLMPlanner(lambda payload: (requests.append(payload) or json.dumps(
        {"skill": "confirm_target", "target_id": node_id})))
    # Lists match the simulator transport; use encoded RGB to avoid unrelated
    # numpy truth-value semantics in its established observation interface.
    planner.set_observation({"rgb": [], "depth": [],
                             "candidate_evidence": current["candidate_evidence"]})
    planner.choose("painting", view)
    assert requests[0]["candidate_visual_evidence"][0]["target_id"] == node_id
    assert "map" not in requests[0]


def test_target_reference_is_forwarded_to_planner_and_verifier():
    import numpy as np
    from cgpsn.map_memory import GlobalMapMemory

    reference = {"encoding": "base64", "mime_type": "image/jpeg", "data": "reference"}
    graph = {"nodes": [{"node_id": "target", "label": "painting", "caption": "",
                         "centroid": [2., 0., 0.], "confidence": .8,
                         "observations": 3, "localization_uncertainty": .1,
                         "metadata": {}}]}
    planner_requests = []
    planner = JsonLLMPlanner(lambda p: (planner_requests.append(p) or
                                         '{"skill":"confirm_target","target_id":"target"}'))
    planner.set_observation({"rgb": [np.zeros((8, 8, 3), dtype=np.uint8)],
                             "depth": [np.ones((8, 8), dtype=np.float32)],
                             "target_image_reference": reference})
    planner.choose("painting", GlobalMapMemory().view(graph, [0, 0, 0], "painting"))
    assert planner_requests[0]["target_reference_image"] == reference
    assert planner.last_diagnostics["target_reference_attached"] is True
    from psn_uav.model_client import multimodal_content
    image_parts = [item for item in multimodal_content(planner_requests[0])
                   if item.get("type") == "image_url"]
    assert any(item["image_url"]["url"].endswith(",reference") for item in image_parts)

    verifier_requests = []
    verifier = VisualTargetVerifier(lambda p: (verifier_requests.append(p) or
                                                '{"target_id":"target","verdict":"matches"}'))
    result = verifier.verify("painting", "target", {
        "image": reference, "target_reference_image": reference,
    })
    assert result["verdict"] == "matches"
    assert verifier_requests[0]["evidence"]["target_reference_image"] == reference
