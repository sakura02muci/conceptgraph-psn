#!/usr/bin/env python3
"""Replay a saved navigation trace offline, or reproduce its simulator collision.

Offline replay measures when the new guard would interrupt a fixed observed
goal. It does not estimate the success of the subsequent replanned trajectory.
Simulator replay calls neither the detector nor a language model.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cgpsn.diagnostics import save_collision_snapshot
from cgpsn.progress import NavigationProgress
from cgpsn.motion import yaw_from_quaternion_xyzw
from cgpsn.task_io import load_task_file
from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap


def audit_progress(episode: dict) -> dict:
    trace = episode.get("action_trace", [])
    goal = next((d for d in episode.get("decisions", []) if d.get("target_position")), None)
    if not trace or goal is None:
        return {"task_id": episode.get("task_id"), "status": "no_target_trace"}
    key = "target:" + goal["target_id"]
    tracker = NavigationProgress()
    tracker.begin(key, goal["target_position"], trace[0]["pose_before"])
    trigger = None
    for action in trace:
        sample = tracker.record(action["pose_after"])
        if sample["stall_reason"]:
            trigger = {"action_index": action["index"], **sample}
            break
    return {
        "task_id": episode.get("task_id"), "fixed_goal_key": key,
        "original_action_count": len(trace), "guard_trigger": trigger,
        "interpretation": "fixed observed-goal replay only; no prediction of replanned task success",
    }


def replay_simulator(episode: dict, output_dir: Path, server_port: int, gpu_id: int) -> dict:
    source = Path(os.environ.get("CGPSN_AERIALDOJO_SOURCE", "/DATA/DATANAS1/AerialDojo/AerialDojo"))
    sys.path.insert(0, str(source))
    from AerialDojo.env_uav import SimpleUAVEnv, UAVEnvConfig
    config = episode["run_configuration"]
    tasks = [task for task in load_task_file(Path(config["task_file"]))
             if str(task.get("episode_id", task.get("task_id"))) == str(episode["task_id"])]
    if len(tasks) != 1:
        raise ValueError("task ID must identify exactly one task")
    trace = episode["action_trace"]
    env = SimpleUAVEnv(tasks=tasks, config=UAVEnvConfig(
        server_host="127.0.0.1", server_port=server_port, gpu_id=gpu_id,
        connect_timeout=60, batch_size=1, max_steps=len(trace) + 5,
        reuse_existing_scenes=True,
        cameras=("0", "1", "2", "3"), motion_mode="teleport", rgb_mode="png",
        depth_mode="float32_m", scene_config_name="scene_collision.jsonc",
        terminate_on_success=False, teleport_settle_seconds=.15,
    ))
    result = {"task_id": episode["task_id"], "actions": [], "collision": False,
              "original_scene_config_sha256": config.get("scene_config_sha256")}
    local_space = LocalFreeSpaceMap(
        resolution_m=config.get("local_map_resolution_m", .5),
        max_range_m=config.get("local_map_max_range_m", 15.),
        body_radius_m=max(config.get("local_map_body_radius_m", .5),
                          config.get("sweep_body_radius_m", .65)),
        body_half_height_m=config.get("horizontal_body_half_height_m", .45),
    )
    try:
        raw = env.reset(batch=tasks)[0]
        print("Simulator reset complete", flush=True)
        for action in trace:
            pose = list(raw["state"]["position"])
            local_space.integrate(
                raw["depth"], pose, yaw_from_quaternion_xyzw(raw["state"]["orientation"]),
                camera_offsets_body=((.55, 0, .08), (0, -.55, .08), (0, .55, .08)),
            )
            drift = math.dist(pose, action["pose_before"])
            if drift > .20:
                result["stopped_reason"] = "pose_drift_exceeds_0.20m"
                result["drift_m"] = drift
                break
            before = raw
            if action.get("collision"):
                # Preserve the exact pre-impact frame even if the next image
                # capture is interrupted or the collision is not reproduced.
                save_collision_snapshot(output_dir / "before_expected_collision", before,
                                        action=action, local_space=local_space)
            step = action.get("step_size")
            kwargs = {} if step is None else {"step_sizes": [float(step)], "is_fixed": False}
            observations, _, dones, infos = env.step([action["action"]], **kwargs)
            raw = observations[0]
            info = {**raw, **(infos[0] if infos else {})}
            diagnostic = info.get("pose_diagnostics") or {}
            collision_info = diagnostic.get("collision_info") or {}
            row = {"index": action["index"], "action": action["action"],
                   "step_size": step, "pose_before": pose,
                   "pose_after": list(raw["state"]["position"]),
                   "collision": bool(info.get("collision")),
                   "collision_info": collision_info, "drift_before_m": drift}
            result["actions"].append(row)
            (output_dir / "simulator_progress.json").write_text(
                json.dumps(result, indent=2, default=lambda v: v.tolist()) + "\n")
            print(json.dumps({k: row[k] for k in ("index", "action", "collision", "drift_before_m")}),
                  flush=True)
            if row["collision"] or action.get("collision"):
                result["evidence_directory"] = save_collision_snapshot(
                    output_dir / "collision_evidence", before, action=row, local_space=local_space)
            if row["collision"]:
                result["collision"] = True
                break
            if dones and dones[0]:
                result["stopped_reason"] = "simulator_done"
                break
    finally:
        env.close(close_scenes=False)
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--simulate", action="store_true")
    parser.add_argument("--server-port", type=int, default=35004)
    parser.add_argument("--gpu-id", type=int, default=4)
    args = parser.parse_args()
    episode = json.loads(args.episode.read_text())
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = audit_progress(episode)
    if args.simulate:
        try:
            report["simulator_replay"] = replay_simulator(episode, args.output_dir,
                                                         args.server_port, args.gpu_id)
        except Exception as exc:
            report["simulator_replay"] = {"status": "error", "type": type(exc).__name__,
                                           "message": str(exc)[:1000]}
    (args.output_dir / "replay_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return int(report.get("simulator_replay", {}).get("status") == "error")


if __name__ == "__main__":
    raise SystemExit(main())
