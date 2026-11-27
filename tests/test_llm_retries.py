import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError

from cgpsn.map_memory import MapView
from cgpsn.navigation_map import render_navigation_map
from cgpsn.planner import JsonLLMPlanner, RetryingPlanner, SceneGraphTargetPlanner
from psn_uav.model_client import ModelClientConfig, OpenAICompatibleClient, multimodal_content


class Response(io.BytesIO):
    pass


def completion(content='{"skill":"return_or_finish"}', **kwargs):
    return Response(json.dumps({"choices": [{"message": {"content": content},
                                             "finish_reason": "stop"}], **kwargs}).encode())


class ModelRetryTests(unittest.TestCase):
    def config(self, **kwargs):
        return ModelClientConfig("https://example.test/v1", "test", retry_backoff_s=0, **kwargs)

    def test_unrestricted_request_omits_generation_controls(self):
        captured = []
        def opener(request, **kwargs):
            captured.append((json.loads(request.data), kwargs))
            return completion()
        client = OpenAICompatibleClient(self.config(), opener=opener)
        client({})
        body, kwargs = captured[0]
        self.assertEqual(set(body), {"model", "messages", "stream"})
        self.assertFalse(body["stream"])
        self.assertIsNone(kwargs["timeout"])

    def test_user_agent_is_explicit_and_preserved_on_retry(self):
        for agent in ("conceptgraph-psn/0.1", "cgpsn-test/1.0"):
            with self.subTest(agent=agent):
                captured = []

                def opener(request, **kwargs):
                    captured.append(request)
                    if len(captured) == 1:
                        raise HTTPError(request.full_url, 502, "Bad Gateway", {},
                                        io.BytesIO(b"upstream unavailable"))
                    return completion()

                config = self.config(max_retries=1, user_agent=agent)
                client = OpenAICompatibleClient(config, opener=opener)
                client({})
                self.assertEqual(len(captured), 2)
                for request in captured:
                    self.assertEqual(request.get_header("User-agent"), agent)
                self.assertEqual(client.last_diagnostics["user_agent"], agent)

    def test_user_agent_config_defaults_and_rejects_invalid_headers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.json"
            payload = {"base_url": "https://example.test/v1", "model": "test"}
            path.write_text(json.dumps(payload))
            self.assertEqual(ModelClientConfig.from_json(path).user_agent,
                             "conceptgraph-psn/0.1")
            payload["user_agent"] = "cgpsn-test/2.0"
            path.write_text(json.dumps(payload))
            self.assertEqual(ModelClientConfig.from_json(path).user_agent,
                             "cgpsn-test/2.0")
        for invalid in (None, "", " ", "client\r\nInjected: value", "client\n", "客户端"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.config(user_agent=invalid)

    def test_http_and_empty_or_invalid_bodies_retry_past_old_limit(self):
        replies = iter([
            HTTPError("https://example.test", 502, "Bad Gateway", {}, io.BytesIO(b"upstream unavailable")),
            Response(b""), Response(b"<html>bad gateway</html>"),
            completion(""), completion([]), completion(usage={"completion_tokens": 3000}),
        ])
        def opener(*args, **kwargs):
            reply = next(replies)
            if isinstance(reply, Exception):
                raise reply
            return reply
        client = OpenAICompatibleClient(self.config(), opener=opener)
        self.assertEqual(json.loads(client({}))["skill"], "return_or_finish")
        self.assertEqual(client.last_diagnostics["attempts"], 6)
        self.assertEqual(client.last_diagnostics["usage"]["completion_tokens"], 3000)

    def test_success_diagnostics_include_request_size_without_prompt_content(self):
        client = OpenAICompatibleClient(self.config(), opener=lambda *a, **k: completion())
        client({"navigation_map": {"encoding": "base64", "mime_type": "image/jpeg", "data": "/9j/ABC"}})
        self.assertGreater(client.last_diagnostics["request_bytes"], 0)
        self.assertGreater(client.last_diagnostics["text_chars"], 0)
        self.assertGreater(client.last_diagnostics["image_base64_chars"], 0)

    def test_http_error_details_redact_configured_secret(self):
        def opener(*args, **kwargs):
            raise HTTPError("https://example.test", 403, "Forbidden", {},
                            io.BytesIO(b"denied credential dummy-private-value"))
        client = OpenAICompatibleClient(self.config(api_key="dummy-private-value", max_retries=0), opener=opener)
        with self.assertRaises(RuntimeError) as caught:
            client({})
        self.assertIn("403", str(caught.exception))
        self.assertIn("[REDACTED]", str(caught.exception))
        self.assertNotIn("dummy-private-value", str(caught.exception))

    def test_complete_sse_error_labeled_event_is_recovered(self):
        raw = (b'event: error\n' b'data: {"choices":[{"message":{"content":"{\\"skill\\":\\"return_or_finish\\"}"},"finish_reason":"stop"}]}\n\n')
        class Stream:
            def __enter__(self): return self
            def __exit__(self, *args): pass
            def read(self): return raw
        client = OpenAICompatibleClient(self.config(), opener=lambda *a, **k: Stream())
        self.assertIn("return_or_finish", client({}))
        self.assertEqual(client.last_diagnostics["response_transport"], "sse_completion")

    def test_invalid_decisions_retry_without_heuristic_or_map_mutation(self):
        view = MapView((0, 0, 0), [], [{"region_id": "r1", "labels": [],
                       "distance_m": 3, "map_quality": 0.7}], [], scan_complete=True)
        replies = iter(["not JSON", '{"skill":"explore_region","region_id":"invented"}',
                        '{"skill":"explore_region","region_id":"r1"}'])
        payloads = []
        def request(payload):
            payloads.append(payload)
            return next(replies)
        planner = RetryingPlanner(JsonLLMPlanner(request), retry_backoff_s=0)
        result = planner.choose("find a vase", view)
        self.assertEqual(result["region_id"], "r1")
        self.assertEqual(planner.last_diagnostics["planner_attempts"], 3)
        self.assertFalse(planner.last_diagnostics["fallback"])
        self.assertIn("previous_validation_error", payloads[1])
        self.assertEqual(view.visited_regions, {})

    def test_cancellation_propagates(self):
        class InterruptedPlanner:
            def choose(self, *args):
                raise KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            RetryingPlanner(InterruptedPlanner()).choose("task", None)

    def test_retrying_planner_stops_without_fallback_after_limit(self):
        class FailedPlanner:
            last_diagnostics = {}
            def choose(self, *args):
                raise RuntimeError("provider unavailable")
        planner = RetryingPlanner(FailedPlanner(), retry_backoff_s=0, max_attempts=2)
        with self.assertRaisesRegex(RuntimeError, "after 2 attempts"):
            planner.choose("task", None)

    def test_navigation_map_is_valid_jpeg(self):
        view = MapView((0, 0, 0), [
            {"node_id": "n1", "label": "tree", "centroid": [4, 2, 0],
             "confidence": 0.8, "observations": 2},
        ], [{"region_id": "r1", "waypoint": [3, 1, 0],
              "center": [4, 2, 0], "navigation_kind": "reachable_frontier"}], [
                  {"node_id": "n1", "label": "tree"},
              ])
        encoded = render_navigation_map(view)
        self.assertEqual(encoded["encoding"], "base64")
        self.assertEqual(encoded["mime_type"], "image/jpeg")
        self.assertTrue(encoded["data"].startswith("/9j/"))

    def test_encoded_map_image_is_multimodal_part_not_json_text(self):
        parts = multimodal_content({"map": {"pose_m": [0, 0, 0]},
                                    "navigation_map": {
                                        "encoding": "base64", "mime_type": "image/jpeg",
                                        "data": "/9j/TEST",
                                    }})
        self.assertEqual(parts[0]["type"], "text")
        self.assertNotIn("/9j/TEST", parts[0]["text"])
        self.assertEqual(parts[-1]["type"], "image_url")
        self.assertTrue(parts[-1]["image_url"]["url"].startswith("data:image/jpeg;base64,"))

    def test_planner_payload_uses_compact_map_and_image(self):
        view = MapView((0, 0, 0), [{
            "node_id": "n1", "label": "tree", "caption": "large tree",
            "centroid": [4, 2, 0], "bbox_min": [3, 1, -1], "bbox_max": [5, 3, 1],
            "confidence": 0.8, "observations": 2,
        }], [{"region_id": "r1", "labels": ["tree"], "waypoint": [3, 1, 0],
               "distance_m": 3, "map_quality": 0.8, "distance_eligible": True,
               "blocked": False}], [{
                   "node_id": "n1", "label": "tree", "distance_m": 4,
                   "confidence": 0.8, "observations": 2, "semantic_overlap": 1,
                   "uncertainty_m": 0.2, "confirmation_attempts": 0,
                   "confirmation_ready": True,
               }], scan_complete=True)
        payloads = []
        planner = JsonLLMPlanner(lambda payload: (payloads.append(payload) or
            '{"skill":"confirm_target","target_id":"n1"}'))
        planner.choose("find tree", view)
        payload = payloads[0]
        self.assertIn("navigation_map", payload)
        self.assertIn("objects", payload["map"])
        self.assertNotIn("bbox_min", payload["map"]["objects"][0])
        self.assertEqual(payload["map"]["objects"][0]["id"], "n1")

    def test_scene_graph_target_selector_sends_object_directory_only(self):
        view = MapView((0, 0, 0), [{
            "node_id": "n1", "label": "tree", "caption": "large tree",
            "centroid": [4, 2, 0], "confidence": 0.8, "observations": 2,
        }], [{"region_id": "r1", "labels": ["tree"], "waypoint": [3, 1, 0],
               "distance_m": 3, "map_quality": 0.8, "distance_eligible": True,
               "blocked": False}], [{
                   "node_id": "n1", "label": "tree", "distance_m": 4,
                   "confidence": 0.8, "observations": 2, "semantic_overlap": 1,
                   "uncertainty_m": 0.2, "confirmation_attempts": 0,
                   "confirmation_ready": True,
               }], scan_complete=True)
        payloads = []
        planner = SceneGraphTargetPlanner(lambda payload: (payloads.append(payload) or
            '{"target_id":"n1","reason":"best semantic match"}'))
        choice = planner.choose("find tree", view)
        self.assertEqual(choice["skill"], "confirm_target")
        self.assertEqual(choice["target_id"], "n1")
        payload = payloads[0]
        self.assertEqual(payload["kind"], "conceptgraph_target_selection")
        self.assertIn("scene_objects", payload)
        self.assertIn("candidate_targets", payload)
        self.assertNotIn("navigation_map", payload)
        self.assertNotIn("edges", payload)
        self.assertNotIn("motion_feedback", payload)


if __name__ == "__main__":
    unittest.main()
