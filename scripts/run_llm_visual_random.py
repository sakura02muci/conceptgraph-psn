#!/usr/bin/env python3
"""Run a reproducible random direct-RGB-D pilot across packaged maps."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / "scripts" / "run_llm_visual.py"
DEFAULT_TASK_ROOT = Path("/DATA/DATANAS1/AerialDojo/SemanticOGS/ID_TESTS/1_BaseTasks")
DEFAULT_MAP_ROOT = Path("/DATA/DATANAS1/UE_EXE/new_maps")


def _task_rows(path: Path) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("tasks", payload.get("data", []))
    if not isinstance(payload, list):
        raise ValueError(f"task file must contain a list: {path}")
    return [row for row in payload if isinstance(row, dict)]


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    complete = [row for row in rows if row.get("status") == "completed"]
    count = len(complete)
    return {
        "selected_tasks": len(rows),
        "completed_tasks": count,
        "failed_launches": sum(row.get("status") == "failed_launch" for row in rows),
        "pending_tasks": sum(row.get("status") == "pending" for row in rows),
        "task_successes": sum(bool(row.get("task_success")) for row in complete),
        "oracle_successes": sum(bool(row.get("oracle_success")) for row in complete),
        "collisions": sum(bool(row.get("collision")) for row in complete),
        "task_success_rate": (sum(bool(row.get("task_success")) for row in complete) / count
                              if count else None),
        "collision_rate": (sum(bool(row.get("collision")) for row in complete) / count
                           if count else None),
        "task_ids": [row["task_id"] for row in rows],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=20)
    parser.add_argument("--seed", type=int, default=20261103)
    parser.add_argument("--task-root", type=Path, default=DEFAULT_TASK_ROOT)
    parser.add_argument("--map-root", type=Path, default=DEFAULT_MAP_ROOT)
    parser.add_argument("--python", type=Path, default=Path(sys.executable))
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model.local.json")
    parser.add_argument("--server-port", type=int, default=35004)
    parser.add_argument("--gpu-id", type=int, default=5)
    parser.add_argument("--max-actions", type=int, default=100)
    parser.add_argument("--llm-timeout-s", type=float, default=120.0)
    parser.add_argument("--llm-retries", type=int, default=1)
    parser.add_argument("--camera-count", type=int, default=1)
    parser.add_argument("--image-max-side", type=int, default=384)
    parser.add_argument("--sim-connect-timeout", type=int, default=120)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/llm_direct_visual_rgbd_random20")
    args = parser.parse_args()
    if (args.count <= 0 or args.max_actions <= 0 or args.llm_timeout_s <= 0
            or args.llm_retries < 0 or not 1 <= args.camera_count <= 4
            or args.image_max_side < 128):
        parser.error("count, max-actions, timeout must be positive and retries non-negative")

    available: list[tuple[Path, dict[str, Any]]] = []
    available_maps = {path.name for path in args.map_root.iterdir()
                      if path.is_dir() and list(path.glob("*.sh"))}
    for task_file in sorted(args.task_root.glob("*_B_Test/Task.json")):
        for task in _task_rows(task_file):
            map_name = str(task.get("map_name") or "")
            task_id = str(task.get("episode_id", task.get("task_id", "")))
            if map_name in available_maps and task_id:
                available.append((task_file, task))
    if len(available) < args.count:
        parser.error(f"only {len(available)} tasks match maps in {args.map_root}; requested {args.count}")

    rng = random.Random(args.seed)
    selected = rng.sample(available, args.count)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output_dir / "task_manifest.json"
    manifest = {
        "policy": "direct_visual_llm_rgbd_no_conceptgraph",
        "random_seed": args.seed,
        "sampling": "uniform without replacement over tasks belonging to packaged maps",
        "map_root": str(args.map_root),
        "task_file_root": str(args.task_root),
        "local_depth_gate_enabled": False,
        "depth_pseudo_color": {"near_m": 0.2, "far_m": 20.0,
                                "blue_near_red_far_black_invalid": True},
        "action_limit_m": [0.25, 1.0],
        "max_actions_per_task": args.max_actions,
        "llm_timeout_s": args.llm_timeout_s,
        "llm_retries": args.llm_retries,
        "camera_count": args.camera_count,
        "image_max_side": args.image_max_side,
        "tasks": [{"index": i, "task_id": str(task.get("episode_id", task.get("task_id"))),
                   "map_name": task.get("map_name"), "task_file": str(path)}
                  for i, (path, task) in enumerate(selected)],
    }
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    results: list[dict[str, Any]] = [
        {"index": i, "task_id": str(task.get("episode_id", task.get("task_id"))),
         "map_name": task.get("map_name"), "status": "pending"}
        for i, (_, task) in enumerate(selected)
    ]
    (args.output_dir / "results.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "summary.json").write_text(
        json.dumps(_summarize(results), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for index, (task_file, task) in enumerate(selected):
        task_id = str(task.get("episode_id", task.get("task_id")))
        command = [str(args.python), str(RUNNER), "--task-file", str(task_file),
                   "--task-id", task_id, "--model-config", str(args.model_config),
                   "--server-port", str(args.server_port), "--gpu-id", str(args.gpu_id),
                   "--sim-connect-timeout", str(args.sim_connect_timeout),
                   "--max-actions", str(args.max_actions), "--disable-depth-gate",
                   "--llm-timeout-s", str(args.llm_timeout_s),
                   "--llm-retries", str(args.llm_retries),
                   "--camera-count", str(args.camera_count),
                   "--image-max-side", str(args.image_max_side),
                   "--output-dir", str(args.output_dir)]
        started = time.monotonic()
        log_path = args.output_dir / f"task_{task_id}.log"
        with log_path.open("w", encoding="utf-8") as log:
            completed = subprocess.run(command, cwd=ROOT, stdout=log,
                                       stderr=subprocess.STDOUT, check=False)
        episode_path = args.output_dir / f"episode_{task_id}.json"
        row: dict[str, Any] = {"index": index, "task_id": task_id,
                               "map_name": task.get("map_name"),
                               "return_code": completed.returncode,
                               "elapsed_s": round(time.monotonic() - started, 2),
                               "log": str(log_path)}
        if completed.returncode == 0 and episode_path.is_file():
            episode = json.loads(episode_path.read_text(encoding="utf-8"))
            row.update({"status": "completed", "task_success": episode.get("task_success"),
                        "oracle_success": episode.get("oracle_success"),
                        "collision": episode.get("collision"),
                        "termination_reason": episode.get("termination_reason"),
                        "action_count": episode.get("action_count"),
                        "final_distance_to_goal": episode.get("final_distance_to_goal"),
                        "episode": str(episode_path)})
        else:
            row["status"] = "failed_launch"
        results[index] = row
        (args.output_dir / "results.json").write_text(
            json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "summary.json").write_text(
            json.dumps(_summarize(results), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)
    print(json.dumps(_summarize(results), ensure_ascii=False, indent=2))
    return 0 if all(row.get("status") == "completed" for row in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
