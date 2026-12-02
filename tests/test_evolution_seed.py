import hashlib
import io
import json
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

from cgpsn import seed_runner
from cgpsn.seed_policy import SeedClient
from cgpsn.seed_prompts import PROMPTS
from scripts import run_sim_smoke


def test_default_runner_sends_seed_prompts_and_executes_only_selected_skills(monkeypatch, tmp_path):
    reference = tmp_path / "target.png"
    Image.new("RGB", (64, 64)).save(reference)
    task_file = tmp_path / "tasks.json"
    task_file.write_text(json.dumps([{"episode_id": "90", "description": "Find the red sign",
                                      "target_image": str(reference), "goal_pose": {"hidden": 12345}}]))
    config = tmp_path / "model.json"
    config.write_text('{"base_url":"http://localhost","model":"fake"}')
    scene = tmp_path / "scene.jsonc"
    scene.write_text("{}")
    provenance = tmp_path / "provenance.json"
    provenance.write_text(json.dumps({"scene_config_path": str(scene),
                                      "scene_config_sha256": hashlib.sha256(scene.read_bytes()).hexdigest()}))
    output = tmp_path / "episode.json"
    monkeypatch.setattr(sys, "argv", ["run_sim_smoke.py", "--task-file", str(task_file), "--task-id", "90",
                                     "--model-config", str(config), "--provenance-json", str(provenance),
                                     "--max-actions", "3", "--max-decisions", "5", "--output", str(output)])
    sent = []
    responses = iter([
        ("llm_visual_grounding", {"target": None}),
        ("plan", {"skill": "confirm_target", "id": "missing"}),
        ("plan", {"skill": "explore_region", "id": "rotl"}),
        ("llm_visual_grounding", {"target": {"camera": "front", "box_xyxy": [390, 390, 610, 610]}}),
        ("plan", {"skill": "confirm_target", "id": "node_000000"}),
        ("verify", {"verdict": "match"}),
        ("plan", {"skill": "stop", "id": None}),
    ])

    def opener(request, **kwargs):
        kind, response = next(responses)
        body = json.loads(request.data)
        sent.append(kind)
        system, user = body["messages"]
        assert system["content"] == PROMPTS[kind]
        payload = json.loads(user["content"][0]["text"])
        assert "policy" not in payload and "goal_pose" not in payload and "distance_to_goal" not in payload
        if kind == "plan":
            assert set(payload["skills"]) == {"explore_region", "confirm_target", "stop"}
            assert set(payload["views"]) == {"front", "left", "right", "down"}
        return io.BytesIO(json.dumps({"choices": [{"message": {"content": json.dumps(response)}}]}).encode())

    monkeypatch.setattr(seed_runner, "SeedClient", lambda config, audit: SeedClient(config, audit, opener=opener))

    class Env:
        actions = []

        def __init__(self, tasks, config):
            assert config["cameras"] == ("0", "1", "2", "3")
            assert not config["terminate_on_success"]

        def frame(self, distance):
            return {"state": {"position": [0., 0., 0.], "orientation": [0., 0., 0., 1.]},
                    "rgb": [np.zeros((64, 64, 3), dtype=np.uint8)] * 4,
                    "depth": [np.full((64, 64), 2.)] * 4,
                    "distance_to_goal": distance}

        def reset(self, batch):
            return [self.frame(2.5)]

        def step(self, actions, *, step_sizes, is_fixed):
            self.actions.extend(zip(actions, step_sizes))
            stop = actions == ["stop"]
            return [self.frame(2.5)], [0.], [stop], [{"termination_reason": "stop" if stop else ""}]

        def close(self, close_scenes):
            assert not close_scenes

    monkeypatch.setitem(sys.modules, "AerialDojo.env_uav", SimpleNamespace(SimpleUAVEnv=Env, UAVEnvConfig=dict))
    run_sim_smoke.main()
    episode = json.loads(output.read_text())
    assert Env.actions == [("rotl", 15.), ("stop", None)]
    assert len(episode["decisions"]) == 4
    assert episode["decisions"][0]["result"] == {"status": "invalid_call"}
    assert episode["decisions"][2]["result"]["verdict"] == "match"
    assert episode["evaluation"] == {"task_success": True, "oracle_success_ever": True, "collision": False}
    audit = tmp_path / episode["model_trace"]
    rows = [json.loads(line) for line in (audit / "requests.jsonl").read_text().splitlines()]
    assert [row["role_type"] for row in rows] == sent
    for row in rows:
        for part in row["messages"][1]["content"]:
            if part["type"] == "image_file":
                file = audit / part["path"]
                assert hashlib.sha256(file.read_bytes()).hexdigest() == file.stem
