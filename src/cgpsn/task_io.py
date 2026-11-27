"""Small task JSON loader shared by the simulator runners."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any


def load_task_file(path: Path, limit: int = 0) -> list[dict[str, Any]]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, list) or any(not isinstance(task, dict) for task in payload):
        raise ValueError(f"expected a JSON array of task objects: {path}")
    tasks = copy.deepcopy(payload)
    for task in tasks:
        pose = task.get("start_pose", {})
        if isinstance(pose, dict) and "start_quaternionr" not in pose and "start_quaternion_xyzw" in pose:
            pose["start_quaternionr"] = list(pose["start_quaternion_xyzw"])
        if "start_quaternionr" not in task and "start_quaternion_xyzw" in task:
            task["start_quaternionr"] = list(task["start_quaternion_xyzw"])
    return tasks[:limit] if limit > 0 else tasks
