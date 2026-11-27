"""Run both skill variants on the original fixed ten tasks, keeping all attempts."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cgpsn.active_navigation import meets_collision_limit
MANIFEST = ROOT / "benchmarks/nisland0_skill_rgbd_fixed10_manifest.json"
RUNNER = ROOT / "experiments/collision_followup_20261114/run.py"


def load(path):
    return json.loads(path.read_text())


def dump(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_cohort(path=MANIFEST):
    manifest = load(path)
    tasks = manifest["task_ids"]
    if len(tasks) != 10 or len(set(tasks)) != 10 or manifest["action_budget"] != 100:
        raise ValueError("The evaluation requires ten distinct frozen tasks and a 100-action budget")
    return manifest


def make_jobs(tasks, candidate="v7"):
    baseline = "v9" if candidate == "v10" else "v6"
    jobs = []
    for index, task in enumerate(tasks):
        variants = (baseline, candidate) if index % 2 == 0 else (candidate, baseline)
        jobs.extend({"task_id": task, "variant": variant, "status": "pending", "attempts": []}
                    for variant in variants)
    return jobs


def episode_metrics(data):
    trace = data["action_trace"]
    return {
        "evaluation": data["evaluation"], "actions": data["action_count"],
        "distance_m": data["simulator_feedback"].get("distance_to_goal"),
        "rotations": sum(action in ("rotl", "rotr") for action in data["actions"]),
        "horizontal_translations": sum(action in ("forward", "backward", "left", "right") for action in data["actions"]),
        "vertical_actions": sum(action in ("ascend", "descend") for action in data["actions"]),
        "translation_distance_m": sum(sum((float(after) - float(before)) ** 2 for before, after in zip(row["pose_before"], row["pose_after"])) ** .5
                                      for row in trace if row["action"] not in ("rotl", "rotr")),
        "trace_collisions": sum(bool(row.get("collision")) for row in trace),
        "motion_checks": len(data["motion_checks"]),
        "denied_motion_checks": sum(row.get("allowed") is False for row in data["motion_checks"]),
        "denied_depth_reasons": dict(Counter(
            row.get("depth_gate_geometry", {}).get("reason", "not_a_depth_check")
            for row in data["motion_checks"] if row.get("allowed") is False)),
        "skill_calls": dict(Counter(row["skill"] for row in data["decisions"])),
        "outcome_reasons": dict(Counter(row.get("execution_reason", "unknown") for row in data["skill_outcomes"])),
    }


def completed_attempt(directory, task, returncode):
    completion = directory / "completion.json"
    cleanup = directory / "cleanup.json"
    return (returncode == 0 and completion.exists() and cleanup.exists()
            and load(completion).get("all_children_completed") is True
            and load(cleanup).get("owned_server_stopped") is True
            and load(cleanup).get("production_configs_unchanged") is True
            and (directory / f"episode_{task}.json").exists())


def pair_checks(baseline, candidate, before_dir, after_dir, task, candidate_name="v7"):
    baseline_name = "v9" if candidate_name == "v10" else "v6"
    checks = {}
    checks["same_start"] = all(abs(before - after) < .005 for before, after in zip(
        baseline["action_trace"][0]["pose_before"], candidate["action_trace"][0]["pose_before"]))
    for key in ("model_config_sha256", "task_file_sha256", "action_budget_per_episode", "max_decisions"):
        checks["same_" + key] = baseline["run_configuration"][key] == candidate["run_configuration"][key]
    checks["same_sensor_scene_config"] = (baseline["scene_geometry_variant"]["actual_config_sha256"]
                                          == candidate["scene_geometry_variant"]["actual_config_sha256"])
    checks["same_instance_manifest"] = load(before_dir / "manifest.json") == load(after_dir / "manifest.json")
    for key in ("sweep_body_radius_m", "horizontal_body_half_height_m", "explore_clearance_reserve_m",
                "confirm_clearance_reserve_m", "vertical_probe_moves"):
        checks["same_" + key] = baseline["motion_policy"][key] == candidate["motion_policy"][key]
    for variant, data, directory in ((baseline_name, baseline, before_dir), (candidate_name, candidate, after_dir)):
        policy = data["motion_policy"]
        receipt = load(directory / f"repair_{task}.json")
        components = receipt.get("components", [])
        expected = {row["actor_path"] + ".StaticMeshComponent0" for row in load(directory / "manifest.json")}
        checks[variant + "_geometry_preserved"] = (len(components) == 9 and not receipt.get("replacements")
            and {row["component_path"] for row in components} == expected
            and all(row.get("material_overrides_preserved") and row.get("transform_preserved")
                    and row.get("mobility") == "Static" and not row.get("actor_replaced") for row in components))
        checks[variant + "_cameras_verified"] = (len(receipt.get("camera_checks", [])) == (4 if candidate_name in ("v9", "v10") else 3)
            and all(row["error_m"] <= .003 for row in receipt["camera_checks"]))
        checks[variant + "_gates_enabled"] = all(policy[key] for key in (
            "horizontal_depth_gate_enabled", "sweep_guard_enabled"))
        checks[variant + "_coverage_policy_correct"] = policy["sweep_coverage_required"] is (variant not in ("v9", "v10"))
        checks[variant + "_flag_correct"] = policy["experimental_skill_control"] is (variant == "v7")
        checks[variant + "_execution_flag_correct"] = bool(policy.get("execution_aware_skills")) is (variant == "v8")
        checks[variant + "_success_first_flag_correct"] = bool(policy.get("success_first_skills")) is (variant in ("v9", "v10"))
        if candidate_name in ("v9", "v10"):
            checks[variant + "_real_up_camera"] = policy.get("real_up_camera") is True
        if candidate_name == "v10":
            checks[variant + "_evidence_flag_correct"] = bool(policy.get("evidence_aware_skills")) is (variant == "v10")
        checks[variant + "_collision_consistent"] = (bool(data["evaluation"]["collision"])
            == any(bool(row.get("collision")) for row in data["action_trace"]))
    return checks


def write_report(output, state):
    groups = {}
    candidate = state.get("candidate", "v7")
    baseline = "v9" if candidate == "v10" else "v6"
    for variant in (baseline, candidate):
        selected = [job for job in state["jobs"] if job["variant"] == variant]
        completed = [job for job in selected if job["status"] == "completed"]
        groups[variant] = {
            "selected": len(selected), "completed": len(completed),
            "successes": sum(job["metrics"]["evaluation"]["task_success"] for job in completed),
            "collisions": sum(job["metrics"]["evaluation"]["collision"] for job in completed),
            "infrastructure_errors": sum(job["status"] == "infrastructure_error" for job in selected),
        }
    pairs = []
    for task in state["task_ids"]:
        matching = {job["variant"]: job for job in state["jobs"] if job["task_id"] == task}
        if all(job["status"] == "completed" for job in matching.values()):
            directories = {variant: Path(job["directory"]) for variant, job in matching.items()}
            data = {variant: load(directory / f"episode_{task}.json") for variant, directory in directories.items()}
            pairs.append({"task_id": task, "checks": pair_checks(data[baseline], data[candidate],
                          directories[baseline], directories[candidate], task, candidate)})
    report = {**state, "groups": groups, "pairs": pairs,
              "complete_fixed10_comparison": all(group["completed"] == 10 for group in groups.values()),
              "all_pair_checks_pass": len(pairs) == 10 and all(all(pair["checks"].values()) for pair in pairs)}
    if candidate in ("v9", "v10"):
        report["success_first_assessment"] = {
            "collision_limit": .40,
            "candidate_within_collision_limit": meets_collision_limit(groups[candidate]["collisions"], groups[candidate]["completed"]),
            "success_improved": all(group["completed"] == 10 for group in groups.values()) and groups[candidate]["successes"] > groups[baseline]["successes"],
            "selection_order": ["collision_rate_at_most_0.40", "maximize_task_success", "exploration_efficiency"],
            "no_zero_collision_requirement": True,
        }
    dump(output / "analysis.json", report)
    lines = ["# 固定10任务技能对照", "", f"状态：{state['status']}", "",
             "固定任务：" + "、".join(state["task_ids"]), "",
             "每组10项，每项100动作/100决策；同模型、材质保留的9组件碰撞修复和相机标定。",
             "这是修复场景/相机下的受控诊断，不与原始未修改场景的旧成绩混算。",
             f"{candidate}保持显式可选；局部到达/视觉匹配不计任务成功。", "",
             "|版本|选定|完成|任务成功|碰撞回合|基础设施失败|", "|---|---:|---:|---:|---:|---:|"]
    for variant, group in groups.items():
        lines.append(f"|{variant}|{group['selected']}|{group['completed']}|{group['successes']}|{group['collisions']}|{group['infrastructure_errors']}|")
    if candidate in ("v9", "v10"):
        lines.extend(["", "本轮按用户目标：导航成功优先；完整10项碰撞最多4项即满足40%约束，不要求零碰撞。",
                      "两版均配置同一新增UpCamera；v9有意使用较小余量、真实升降深度、未知地图短步试探和三维进展，v6保留旧策略。",
                      "未知地图覆盖不再是v9硬门槛，但实时机体包络内的实测障碍仍拒绝；饱和远深度与缺失深度区分记录。",
                      f"{candidate}满足本组碰撞约束：{report['success_first_assessment']['candidate_within_collision_limit']}；成功数提高：{report['success_first_assessment']['success_improved']}。"])
    lines.extend(["", f"|任务|{baseline}终距(m)|{candidate}终距(m)|{baseline}终止|{candidate}终止|", "|---|---:|---:|---|---|"])
    for task in state["task_ids"]:
        matching = {job["variant"]: job for job in state["jobs"] if job["task_id"] == task}
        cells = []
        reasons = []
        for variant in (baseline, candidate):
            job = matching[variant]
            distance = job.get("metrics", {}).get("distance_m")
            cells.append(f"{distance:.3f}" if distance is not None else "—")
            reasons.append(job.get("metrics", {}).get("evaluation", {}).get("termination_reason", job["status"]))
        lines.append("|" + "|".join([task, *cells, *reasons]) + "|")
    if candidate == "v10":
        lines = [line for line in lines if not line.startswith(("两版均配置同一新增UpCamera；v9", "未知地图覆盖不再是v9"))]
        lines.extend(["", "本组以v9为基线；v10增加五视角语义、独立视觉关联、近期裁剪证据、多样候选和三维冷却。",
                      "两版运动门控、机体包络、真实UpCamera、九组件场景修正和100动作预算相同。未使用目标查询图。"] )
    lines.extend(["", f"完整10对核验通过：{report['all_pair_checks_pass']}。",
                  "基础设施中断最多重试1次，原始尝试全部保留；已完成的导航失败/碰撞不重跑。",
                  "每任务每版本一次，LLM非确定；不能当作统计显著改善或完整3D安全证明。", ""])
    (output / "REPORT.md").write_text("\n".join(lines))


def stop_owned_tree(process):
    import psutil

    if process.poll() is not None:
        return
    parent = psutil.Process(process.pid)
    owned = parent.children(recursive=True)
    for child in reversed(owned):
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    process.terminate()
    _, alive = psutil.wait_procs(owned, timeout=20)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    process.wait(timeout=30)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gpus", type=int, nargs="+", default=[4, 5, 6])
    parser.add_argument("--candidate", choices=("v7", "v8", "v9", "v10"), default="v7")
    parser.add_argument("--slots-per-gpu", type=int, choices=(1, 2), default=1)
    parser.add_argument("--launch-gap", type=float, default=60.)
    parser.add_argument("--port-base", type=int, default=35400)
    parser.add_argument("--endpoint-base", type=int, default=38400)
    args = parser.parse_args()
    if args.launch_gap < 0 or len(set(args.gpus)) != len(args.gpus):
        parser.error("Launch gap must be nonnegative and GPUs must be distinct")
    cohort = load_cohort()
    slots = args.gpus * args.slots_per_gpu
    ports = [port for slot in range(40)
             for port in (args.port_base + slot, args.endpoint_base + 4 * slot, args.endpoint_base + 4 * slot + 1)]
    if len(set(ports)) != len(ports) or any(not 1024 <= port <= 65535 for port in ports):
        parser.error("Ports must be distinct unprivileged TCP ports")
    for port in ports:
        with socket.socket() as check:
            check.bind(("127.0.0.1", port))
    output = args.output.resolve()
    output.mkdir()
    dump(output / "manifest.json", cohort)
    sources = sorted(set([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/*.py"), RUNNER, MANIFEST]))
    hashes = {str(path.relative_to(ROOT)): digest(path) for path in sources}
    for path in sources:
        destination = output / "code" / path.relative_to(ROOT)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    state = {"status": "running", "candidate": args.candidate,
             "task_ids": cohort["task_ids"], "jobs": make_jobs(cohort["task_ids"], args.candidate),
             "source_sha256": hashes, "official_benchmark": False, "max_actions": 100, "max_decisions": 100,
             "model_config_sha256": digest(ROOT / "configs/model.local.json"),
             "slots": slots, "launch_gap_seconds": args.launch_gap, "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if args.candidate in ("v9", "v10"):
        state["evaluation_objective"] = {"primary": "navigation_task_success", "collision_rate_limit": .40,
                                         "same_real_up_camera_both_variants": True}
    dump(output / "protocol.json", state)
    work = queue.Queue()
    for index, job in enumerate(state["jobs"]):
        job["job_index"] = index
        work.put(job)
    lock = threading.Lock()
    launch_lock = threading.Lock()
    last_start = [0.]

    def worker(slot, gpu):
        while True:
            try:
                job = work.get_nowait()
            except queue.Empty:
                return
            try:
                for attempt in (1, 2):
                    if any(digest(ROOT / name) != expected for name, expected in hashes.items()):
                        raise RuntimeError("Frozen source changed during evaluation")
                    if digest(ROOT / "configs/model.local.json") != state["model_config_sha256"]:
                        raise RuntimeError("Model configuration changed during evaluation")
                    directory = output / f"{job['variant']}_{job['task_id']}_attempt{attempt}"
                    command = [sys.executable, "-u", str(RUNNER), "--output", str(directory),
                               "--camera-down-m", ".4", "--refresh-components", "--include-statue-base",
                               "--max-actions", "100", "--max-decisions", "100", "--tasks", job["task_id"]]
                    if job["variant"] == "v7":
                        command.append("--experimental-skill-control")
                    if job["variant"] == "v8":
                        command.extend(["--execution-aware-skills", "--grounded-descent-moves", "8"])
                    if args.candidate in ("v9", "v10"):
                        command.append("--up-camera")
                    if job["variant"] in ("v9", "v10"):
                        command.append("--success-first-skills")
                    if job["variant"] == "v10":
                        command.append("--evidence-aware-skills")
                    allocation = job["job_index"] * 2 + attempt - 1
                    env = os.environ.copy()
                    env.update(CGPSN_FOLLOWUP_GPU=str(gpu), CGPSN_FOLLOWUP_PORT=str(args.port_base + allocation),
                               CGPSN_FOLLOWUP_ENDPOINT=str(args.endpoint_base + 4 * allocation), OMP_NUM_THREADS="4")
                    with launch_lock:
                        time.sleep(max(0., args.launch_gap - (time.monotonic() - last_start[0])))
                        log = (output / f"{directory.name}.log").open("w")
                        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=log,
                                                   stderr=subprocess.STDOUT, start_new_session=True)
                        last_start[0] = time.monotonic()
                    with lock:
                        job.update(status="running", gpu=gpu, directory=str(directory))
                        receipt = {"directory": str(directory), "pid": process.pid, "command": command,
                                   "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
                        job["attempts"].append(receipt)
                        write_report(output, state)
                        print("START", job["variant"], job["task_id"], "attempt", attempt, "GPU", gpu, flush=True)
                    try:
                        returncode = process.wait(timeout=1800)
                    except subprocess.TimeoutExpired:
                        stop_owned_tree(process)
                        returncode = -signal.SIGTERM
                    finally:
                        log.close()
                    with lock:
                        receipt.update(returncode=returncode, finished_at=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
                        if completed_attempt(directory, job["task_id"], returncode):
                            data = load(directory / f"episode_{job['task_id']}.json")
                            job.update(status="completed", metrics=episode_metrics(data))
                            receipt["completed_episode"] = True
                            write_report(output, state)
                            print("DONE", job["variant"], job["task_id"], job["metrics"]["evaluation"], flush=True)
                            break
                        receipt["completed_episode"] = False
                        job["status"] = "retry_pending" if attempt == 1 else "infrastructure_error"
                        write_report(output, state)
                        print("INTERRUPTED", job["variant"], job["task_id"], "attempt", attempt, flush=True)
            except Exception as error:
                with lock:
                    job.update(status="infrastructure_error", error=repr(error))
                    write_report(output, state)
                print("ERROR", job["variant"], job["task_id"], repr(error), flush=True)
            finally:
                work.task_done()

    write_report(output, state)
    with ThreadPoolExecutor(max_workers=len(slots)) as executor:
        futures = [executor.submit(worker, slot, gpu) for slot, gpu in enumerate(slots)]
        for future in futures:
            future.result()
    state["status"] = "complete" if all(job["status"] == "completed" for job in state["jobs"]) else "finished_with_infrastructure_errors"
    state["finished_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    state["frozen_sources_unchanged"] = all(digest(ROOT / name) == expected for name, expected in hashes.items())
    write_report(output, state)
    return 0 if state["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
