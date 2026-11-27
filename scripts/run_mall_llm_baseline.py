#!/usr/bin/env python3
"""Run the U_Mall_0 BaseTask front RGB-D + official reference baseline."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import replace
import csv
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import socket
import subprocess
import sys
import time
from urllib.parse import urlsplit

from PIL import Image

from run_llm_visual import ROOT, _depth_colormap, _image_payload
from cgpsn.task_io import load_task_file
from psn_uav.model_client import (
    ModelClientConfig, ModelRequestError, OpenAICompatibleClient, multimodal_content,
)


DATA = Path(os.environ.get("CGPSN_AERIALDOJO_DATA_ROOT", "/DATA/DATANAS1/AerialDojo"))
SIM = Path(os.environ.get("CGPSN_AERIALDOJO_SOURCE", str(DATA / "AerialDojo")))
MAPS = Path(os.environ.get("CGPSN_MAP_ROOT", "/DATA/DATANAS1/UE_EXE/new_maps"))
SPLIT = Path("ID_TESTS/1_BaseTasks/U_Mall_0_B_Test/Task.json")
SCENE = SIM / "config/sim_config/scene_collision.jsonc"
ACTIONS = (
    "forward", "backward", "left", "right", "ascend", "descend", "rotl", "rotr", "stop",
)
RADIUS = 3.0
BUDGET = 100
COUNT = 200
SEED = 20261118
MAX_INVALID_PER_STEP = 3
SWEEP_FAILURE_LIMIT = 3
CONTROL_PORT = 36820
ENDPOINT_PORT = 38200
SOURCE = Path(__file__).resolve()
PROMPT = (
    "Find the object specified by the task and its reference image. Use the current front "
    "RGB view and the aligned metric depth image to choose your next action. "
    "Depth colors run from blue (near, 0.2 m) through cyan, green and yellow to red "
    "(far, 20 m); black is invalid or outside the displayed range. "
    "Translations move 1 metre relative to the current heading; rotl and rotr turn "
    "15 degrees. Stop when you believe the target is within 3 metres. "
    "Return a JSON object with one action field."
)
MATCHED_PROMPT = (
    "Find the object specified by the task and its reference image. Use the current front "
    "RGB view and the aligned metric depth image to choose your next action. "
    "Depth colors run from blue (near, 0.2 m) through cyan, green and yellow to red "
    "(far, 20 m); black is invalid or outside the displayed range. "
    "For forward, backward, left and right, choose a step_m between 0.5 and 1.0 metres. "
    "Ascend and descend move 0.5 metres. rotl and rotr turn 15 degrees. "
    "Stop when you believe the target is within 3 metres. "
    "Return JSON with action and step_m for a translation."
)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")
    temp.replace(path)


def manifest_for(model_path, matched_manifest_path=None):
    semantic = DATA / "SemanticOGS" / SPLIT
    image_tasks = DATA / "ImageOGS" / SPLIT
    tasks = load_task_file(semantic)
    image_rows = load_task_file(image_tasks)
    images = {str(x["episode_id"]): x for x in image_rows}
    ids = {str(t["episode_id"]) for t in tasks}
    if len(tasks) != 1235 or len(ids) != len(tasks) or ids != images.keys():
        raise ValueError("unexpected BaseTask population or image-task IDs")
    if any(x["map_name"] != "U_Mall_0" or str(x["used-in-train"]) != "0" for x in tasks):
        raise ValueError("unexpected map or training task")
    source_manifest = None
    if matched_manifest_path is None:
        sample = random.Random(SEED).sample(tasks, COUNT)
    else:
        matched_manifest_path = matched_manifest_path.resolve()
        source_manifest = json.loads(matched_manifest_path.read_text(encoding="utf-8"))
        task_ids = [str(task_id) for task_id in source_manifest.get("task_ids", [])]
        if len(task_ids) != 100 or len(set(task_ids)) != len(task_ids):
            raise ValueError("matched source must contain 100 distinct task_ids")
        by_id = {str(task["episode_id"]): task for task in tasks}
        try:
            sample = [by_id[task_id] for task_id in task_ids]
        except KeyError as exc:
            raise ValueError(f"matched source contains an unknown task ID: {exc.args[0]}") from exc
    catalog = []
    for task in sample:
        tid = str(task["episode_id"])
        image_task = images[tid]
        for key in ("map_name", "start_pose", "goal_pose", "goal_object_name", "category"):
            if task[key] != image_task[key]:
                raise ValueError(f"reference alignment failed for {tid}: {key}")
        image = (image_tasks.parent / image_task["image"]).resolve(strict=True)
        if not image.is_relative_to(image_tasks.parent.resolve()):
            raise ValueError(f"reference escapes the official image directory: {tid}")
        with Image.open(image) as im:
            im.verify()
        catalog.append({"episode_id": tid, "category": task["category"],
                        "reference": str(image), "reference_sha256": sha(image)})
    model = ModelClientConfig.from_json(model_path)
    manifest = {
        "map": "U_Mall_0", "population": len(tasks), "count": COUNT, "seed": SEED,
        "sampling": "uniform without replacement over all 1235 test tasks in source order",
        "semantic_tasks": str(semantic), "semantic_tasks_sha256": sha(semantic),
        "image_tasks": str(image_tasks), "image_tasks_sha256": sha(image_tasks),
        "scene_config": str(SCENE), "scene_config_sha256": sha(SCENE),
        "model": model.model, "model_config_sha256": sha(model_path),
        "source_sha256": {str(path): sha(path) for path in (
            SOURCE, ROOT / "scripts/run_llm_visual.py", ROOT / "src/psn_uav/model_client.py",
            SIM / "AerialDojo/env_uav.py", SIM / "AerialDojo/env_utils_uav.py",
        )},
        "execution_revisions": [],
        "observations": ["front_rgb", "front_depth_m_pseudocolor", "task_prompt", "official_reference"],
        "image_max_side": 384, "history": False, "action_menu": ACTIONS,
        "move_m": 1.0, "turn_deg": 15.0, "action_budget": BUDGET, "success_radius_m": RADIUS,
        "policy_safety_gate": False, "simulator_collision": True, "terminate_on_success": False,
        "invalid_outputs": "retry same frame, no action substitution; third consecutive invalid ends episode",
        "metrics": {"SR": "explicit Stop within 3 m and no collision",
                    "OSR": "any recorded pose including reset within 3 m, including before later collision",
                    "CR": "episode has a simulator collision", "DTS": "mean final 3D distance in metres",
                    "FSR": "OSR minus SR"},
        "prompt": PROMPT, "tasks": catalog,
    }
    if source_manifest is not None:
        manifest.update({
            "count": len(catalog), "seed": None,
            "sampling": "exact task_ids copied from the latest strategy manifest",
            "matched_source_manifest": str(matched_manifest_path),
            "matched_source_manifest_sha256": sha(matched_manifest_path),
            "matched_step_protocol": {
                "horizontal_step_range_m": [0.5, 1.0],
                "vertical_step_m": 0.5,
                "turn_degrees": 15.0,
                "model_selects_horizontal_step": True,
            },
            "prompt": MATCHED_PROMPT,
        })
    return manifest


class DirectModel(OpenAICompatibleClient):
    def __init__(self, config, prompt):
        super().__init__(config)
        self.prompt = prompt

    def _messages(self, payload):
        return [
            {"role": "system", "content": self.prompt},
            {"role": "user", "content": multimodal_content(payload)},
        ]


def make_payload(raw, task, reference, matched=False):
    if len(raw.get("rgb", [])) != 1 or len(raw.get("depth", [])) != 1:
        raise RuntimeError("expected exactly one front RGB and one depth frame")
    depth = _depth_colormap(raw["depth"][0])
    if depth is None:
        raise RuntimeError("invalid front depth format")
    return {
        "task": str(task["description"]),
        "allowed_actions": ACTIONS,
        "output": ('{"action":"one of the allowed_actions", "step_m": 0.75}'
                   if matched else '{"action":"one of the allowed_actions"}'),
        "front_rgb": _image_payload(raw["rgb"][0], max_side=384),
        "front_depth_m_pseudocolor": _image_payload(depth, max_side=384),
        "official_reference": reference,
    }


def parse_action(response, matched=False):
    data = json.loads(response)
    if not isinstance(data, dict) or not isinstance(data.get("action"), str):
        raise ValueError("expected a JSON action string")
    action = data["action"].strip().lower()
    if action not in ACTIONS:
        raise ValueError("action is not supported by the simulator")
    if not matched:
        return action, None
    if action in {"forward", "backward", "left", "right"}:
        step = data.get("step_m")
        if isinstance(step, bool):
            raise ValueError("step_m must be a number")
        try:
            step = float(step)
        except (TypeError, ValueError) as exc:
            raise ValueError("translation requires numeric step_m") from exc
        if not math.isfinite(step) or not 0.5 <= step <= 1.0:
            raise ValueError("horizontal step_m must be between 0.5 and 1.0")
        return action, step
    if action in {"ascend", "descend"}:
        return action, 0.5
    return action, None


def finite_distance(raw):
    distance = float(raw["distance_to_goal"])
    if not math.isfinite(distance) or distance < 0.0:
        raise ValueError("invalid evaluator distance")
    return distance


def episode_scores(reason, final, minimum, collision):
    return {
        "SR": reason == "stop" and not collision and final <= RADIUS,
        "OSR": minimum <= RADIUS,
        "CR": bool(collision),
        "DTS": final,
    }


class SweepExecutionError(RuntimeError):
    pass


def run_episode(env, model, task, item, checkpoint, abort_file, matched=False):
    reference = _image_payload(Path(item["reference"]), max_side=384)
    raw = env.reset(batch=[task])[0]
    if math.dist(raw["pose"][:3], task["start_pose"]["start_position"]) > 0.10:
        raise RuntimeError("simulator reset pose differs from the benchmark")
    initial = finite_distance(raw)
    distances = [initial]
    trace = []
    invalid = calls = 0
    started = time.monotonic()
    reason = str(raw.get("termination_reason") or "")
    if raw.get("done") or raw.get("collision") or reason:
        raise RuntimeError("episode not at a valid nonterminal reset")
    for _ in range(BUDGET):
        if abort_file.exists():
            raise InterruptedError("batch paused")
        payload = make_payload(raw, task, reference, matched=matched)
        action = None
        step_size = None
        for _ in range(MAX_INVALID_PER_STEP):
            calls += 1
            response = model(payload)
            try:
                action, step_size = parse_action(response, matched=matched)
                break
            except (ValueError, TypeError):
                invalid += 1
        if action is None:
            reason = "invalid_output_limit"
            break
        try:
            if matched:
                observations, _, dones, infos = env.step(
                    [action], step_sizes=[step_size], is_fixed=False)
            else:
                observations, _, dones, infos = env.step([action], is_fixed=True)
        except RuntimeError as exc:
            if str(exc) != "movePosesWithSweep failed during teleport step":
                raise
            save(checkpoint, {"task_id": item["episode_id"], "calls": calls,
                              "invalid_outputs": invalid, "actions": trace,
                              "status": "sweep_error", "unconfirmed_action": action})
            raise SweepExecutionError(str(exc)) from exc
        raw = observations[0]
        info = infos[0]
        distance = finite_distance(info)
        distances.append(distance)
        trace.append({
            "action": action, **({"step_m": step_size} if step_size is not None else {}),
            "pose": raw["pose"], "distance_m": distance,
            "collision": bool(info["collision"]), "request": dict(model.last_diagnostics),
        })
        save(checkpoint, {"task_id": item["episode_id"], "calls": calls,
                          "invalid_outputs": invalid, "actions": trace})
        if dones[0]:
            reason = str(info["termination_reason"])
            break
    if reason not in {"stop", "collision", "max_steps", "invalid_output_limit"}:
        raise RuntimeError("simulator did not report a valid terminal reason")
    if reason == "max_steps" and len(trace) != BUDGET:
        raise RuntimeError("simulator truncated before the action budget")
    if reason == "stop" and (not trace or trace[-1]["action"] != "stop"):
        raise RuntimeError("stop termination without an executed model Stop")
    collision = any(row["collision"] for row in trace)
    return {
        "task_id": item["episode_id"], "category": item["category"], "model": model.config.model,
        "reference_sha256": item["reference_sha256"], "termination": reason,
        "action_count": len(trace), "model_calls": calls, "invalid_outputs": invalid,
        "initial_distance_m": initial, "min_distance_m": min(distances),
        "actions": trace, "elapsed_s": round(time.monotonic() - started, 2),
        **episode_scores(reason, distances[-1], min(distances), collision),
    }


def worker(args, manifest):
    sys.path.insert(0, str(SIM))
    from AerialDojo.env_uav import SimpleUAVEnv, UAVEnvConfig
    from AerialDojo.env_utils_uav import DEFAULT_ACTION_SETTINGS, VALID_ACTIONS

    if tuple(VALID_ACTIONS) != ACTIONS or any(getattr(DEFAULT_ACTION_SETTINGS, key) != value
            for key, value in (("forward_step", 1.), ("lateral_step", 1.),
                               ("vertical_step", 1.), ("turn_degrees", 15.))):
        raise RuntimeError("simulator action settings do not match the protocol")
    output = args.output.resolve()
    model_config = ModelClientConfig.from_json(args.model_config)
    matched = bool(manifest.get("matched_step_protocol"))
    model = DirectModel(replace(model_config, timeout_s=120, max_retries=2),
                        MATCHED_PROMPT if matched else PROMPT)
    tasks = {str(t["episode_id"]): t for t in load_task_file(Path(manifest["semantic_tasks"]))}
    shard = manifest["tasks"][args.worker::args.workers]
    todo = [item for item in shard if not (output / "episodes" / f'{item["episode_id"]}.json').exists()]
    if not todo:
        return 0
    config = UAVEnvConfig(server_port=CONTROL_PORT + args.port_offset + args.worker,
                          gpu_id=args.gpus[args.worker], connect_timeout=120,
                          batch_size=1, max_steps=BUDGET, success_distance=RADIUS,
                          cameras=("0",), motion_mode="teleport", rgb_mode="png",
                          depth_mode="float32_m", terminate_on_success=False,
                          scene_config_name=SCENE.name, teleport_settle_seconds=0.15)
    env = SimpleUAVEnv(tasks=[tasks[todo[0]["episode_id"]]], config=config)
    abort_file = output / "pause.json"
    deferred = set()
    consecutive_sweep_errors = 0
    try:
        for item in todo:
            if abort_file.exists():
                break
            tid = item["episode_id"]
            checkpoint = output / "attempts" / f"w{args.worker}_{tid}_{time.time_ns()}.json"
            try:
                result = run_episode(env, model, tasks[tid], item, checkpoint, abort_file,
                                     matched=matched)
            except ModelRequestError as exc:
                message = str(exc)
                code = next((code for code in ("DAILY_LIMIT_EXCEEDED", "insufficient_quota",
                                               "RATE_LIMIT_EXCEEDED") if code.lower() in message.lower()), None)
                # Per-worker error records avoid races among simultaneous provider failures.
                failure = {"status": "provider_error", "worker": args.worker, "task_id": tid,
                           "http_status": exc.status_code, "provider_code": code,
                           "retryable": exc.retryable}
                save(output / f"worker_{args.worker}_error.json", failure)
                if not abort_file.exists():
                    save(output / f"pause_worker_{args.worker}.json", failure)
                print(json.dumps(failure), flush=True)
                return 2
            except SweepExecutionError:
                consecutive_sweep_errors += 1
                retry = tid not in deferred
                failure = {"status": "sweep_error", "worker": args.worker,
                           "task_id": tid, "checkpoint": str(checkpoint.relative_to(output)),
                           "retry_deferred": retry, "consecutive_errors": consecutive_sweep_errors}
                print(json.dumps(failure), flush=True)
                if consecutive_sweep_errors >= SWEEP_FAILURE_LIMIT:
                    if not abort_file.exists():
                        save(output / f"pause_worker_{args.worker}.json", failure)
                    return 1
                if retry:
                    deferred.add(tid)
                    todo.append(item)
                continue
            except InterruptedError:
                break
            consecutive_sweep_errors = 0
            save(output / "episodes" / f"{tid}.json", result)
            checkpoint.unlink(missing_ok=True)
            print(json.dumps({k: v for k, v in result.items() if k != "actions"}), flush=True)
    finally:
        env.close()
    return 0


def summarize(output, manifest):
    rows = []
    for item in manifest["tasks"]:
        path = output / "episodes" / f'{item["episode_id"]}.json'
        if path.is_file():
            raw = json.loads(path.read_text())
            if (raw["task_id"] != item["episode_id"] or raw["reference_sha256"] != item["reference_sha256"]
                    or raw["model"] != manifest["model"] or raw["action_count"] != len(raw["actions"])
                    or raw["action_count"] > BUDGET or any(a["action"] not in ACTIONS for a in raw["actions"])):
                raise ValueError(f"result does not match the frozen protocol: {path}")
            rows.append({k: v for k, v in raw.items() if k != "actions"})
    n = len(rows)
    counts = {key: sum(r[key] for r in rows) for key in ("SR", "OSR", "CR")}
    planned = int(manifest["count"])
    summary = {"planned": planned, "completed": n, "scores_are_final": n == planned,
               **{key: count / n if n else None for key, count in counts.items()},
               "DTS_m": sum(r["DTS"] for r in rows) / n if n else None,
               "FSR": (counts["OSR"] - counts["SR"]) / n if n else None,
               "counts": counts, "terminal_reasons": Counter(r["termination"] for r in rows),
               "model_calls_on_completed_episodes": sum(r["model_calls"] for r in rows)}
    save(output / "summary.json", summary)
    if rows:
        with (output / "results.csv.tmp").open("w", newline="", encoding="utf-8") as stream:
            csv_writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            csv_writer.writeheader()
            csv_writer.writerows(rows)
        (output / "results.csv.tmp").replace(output / "results.csv")
    return summary


def port_open(port):
    with socket.socket() as sock:
        sock.settimeout(0.25)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def stop_group(process):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def batch(args, manifest):
    output = args.output.resolve()
    if summarize(output, manifest)["scores_are_final"]:
        return 0
    args.model_config = args.model_config.resolve()
    model = ModelClientConfig.from_json(args.model_config)
    host = urlsplit(model.base_url).hostname
    env = os.environ.copy()
    env["PYTHONPATH"] = os.pathsep.join((str(ROOT / "src"), str(SIM)))
    env["PYTHONUNBUFFERED"] = "1"
    env["NO_PROXY"] = env["no_proxy"] = ",".join(filter(None, (
        env.get("NO_PROXY"), host, "127.0.0.1", "localhost",
    )))
    for filename in ["pause.json", *(f"pause_worker_{i}.json" for i in range(args.workers))]:
        old = output / filename
        if old.exists():
            old.replace(output / "attempts" / f"{time.time_ns()}_{filename}")
    servers, workers = [], []
    for i in range(args.workers):
        control = CONTROL_PORT + args.port_offset + i
        endpoint = ENDPOINT_PORT + args.port_offset * 10 + 10 * i
        if any(port_open(p) for p in (control, endpoint, endpoint + 1)):
            raise RuntimeError(f"simulation port occupied for worker {i}")
    try:
        for i in range(args.workers):
            server_config = output / f"server_{i}.json"
            save(server_config, {"gpus": [args.gpus[i]], "server": {
                "host": "127.0.0.1", "port": CONTROL_PORT + args.port_offset + i, "root_path": str(MAPS),
                "endpoint_base_port": ENDPOINT_PORT + args.port_offset * 10 + 10 * i, "launch_wait": 25,
                "scene_launch_interval": 5, "log_dir": str(output / "server_logs" / f"w{i}"),
            }})
            with (output / f"server_{i}.log").open("a") as log:
                server = subprocess.Popen([
                    sys.executable, "-m", "AerialDojo.projectairsim_plugin.ProjectAirSimSimulatorServerTool",
                    "--config", str(server_config), "--low_graphics", "--low_graphics_width", "320",
                    "--low_graphics_height", "240", "--texture_pool_size_mb", "256",
                ], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            servers.append(server)
        deadline = time.monotonic() + 30
        while not all(port_open(CONTROL_PORT + args.port_offset + i) for i in range(args.workers)):
            if any(p.poll() is not None for p in servers) or time.monotonic() >= deadline:
                raise RuntimeError("simulation server startup failed; see server logs")
            time.sleep(0.5)
        for i in range(args.workers):
            if workers and ((output / "pause.json").exists()
                            or any(output.glob("pause_worker_*.json"))
                            or any(p.poll() not in (None, 0) for p in workers)):
                break
            with (output / f"worker_{i}.log").open("a") as log:
                process = subprocess.Popen([
                    sys.executable, str(SOURCE), "--output", str(output), "--model-config", str(args.model_config),
                    "--workers", str(args.workers), "--gpus", *map(str, args.gpus),
                    "--port-offset", str(args.port_offset), "--worker", str(i),
                ], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            workers.append(process)
            if i + 1 < args.workers:
                save(output / "run_state.json", {"status": "starting",
                                               "worker_pids": [p.pid for p in workers],
                                               "server_pids": [p.pid for p in servers]})
                time.sleep(args.worker_start_interval)
        save(output / "run_state.json", {"status": "running", "worker_pids": [p.pid for p in workers],
                                       "server_pids": [p.pid for p in servers]})
        while any(p.poll() is None for p in workers):
            errors = [p.returncode for p in workers if p.poll() not in (None, 0)]
            pause_records = list(output.glob("pause_worker_*.json"))
            if (errors or pause_records) and not (output / "pause.json").exists():
                failure = json.loads(pause_records[0].read_text()) if pause_records else {
                    "status": "worker_error", "return_codes": errors,
                }
                save(output / "pause.json", failure)
            summarize(output, manifest)
            time.sleep(5)
    finally:
        for process in reversed(workers + servers):
            stop_group(process)
        report = summarize(output, manifest)
        save(output / "run_state.json", {"status": "complete" if report["scores_are_final"] else "incomplete",
                                        "worker_exit_codes": [p.poll() for p in workers],
                                        "completed": report["completed"]})
    print(json.dumps(report, ensure_ascii=False), flush=True)
    return 0 if report["scores_are_final"] else 2


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model.local.json")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--worker-start-interval", type=int, default=1,
                        help="seconds between worker launches")
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 3, 4])
    parser.add_argument("--port-offset", type=int, default=0)
    parser.add_argument("--matched-manifest", type=Path,
                        help="reuse the exact task_ids from a strategy manifest and use matched steps")
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--worker", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (not 1 <= args.workers <= len(args.gpus) or len(set(args.gpus)) != len(args.gpus)
            or args.port_offset < 0 or args.port_offset + args.workers >= 100):
        parser.error("provide a distinct GPU for each worker")
    if args.worker_start_interval < 0:
        parser.error("worker start interval must be nonnegative")
    args.output = args.output.resolve()
    manifest_path = args.output / "manifest.json"
    if args.worker is not None:
        return worker(args, json.loads(manifest_path.read_text()))
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "batch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for directory in ("attempts", "episodes"):
            (args.output / directory).mkdir(exist_ok=True)
        manifest = manifest_for(args.model_config, args.matched_manifest)
        if manifest_path.is_file():
            frozen = json.loads(manifest_path.read_text())
            expected, actual = json.loads(json.dumps(manifest)), dict(frozen)
            expected.pop("source_sha256")
            expected.pop("execution_revisions", None)
            actual.pop("source_sha256")
            revisions = actual.pop("execution_revisions", [])
            if actual != expected:
                raise RuntimeError("frozen sample, model, or task inputs changed; use a new output location")
            current_sources = manifest["source_sha256"]
            if not revisions:
                revisions.append({"recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                  "source_sha256": frozen["source_sha256"]})
            if revisions[-1]["source_sha256"] != current_sources:
                revisions.append({"recorded_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                  "source_sha256": current_sources})
            manifest["source_sha256"] = frozen["source_sha256"]
            manifest["execution_revisions"] = revisions
            save(manifest_path, manifest)
        if not manifest_path.exists():
            save(manifest_path, manifest)
        if args.prepare:
            print(json.dumps(summarize(args.output, manifest)))
            return 0
        return batch(args, manifest)


if __name__ == "__main__":
    raise SystemExit(main())
