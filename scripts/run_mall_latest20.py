"""Freeze and report a latest-policy-only rolling U_Mall_0 evaluation."""

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import random
from statistics import fmean
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

from run_mall_llm_baseline import DATA, SCENE, SPLIT, Image, load_task_file, save, sha


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/model.local.json"
SOURCES = [ROOT / path for path in (
    "scripts/run_mall_latest20.py", "scripts/run_mall_latest20_worker.sh",
    "scripts/run_pilot_eval.py", "scripts/run_sim_smoke.py", "src/cgpsn/first_step_navigation.py",
    "src/cgpsn/navigation_skills.py", "src/cgpsn/sim_options.py", "src/cgpsn/llm_grounding.py",
    "src/cgpsn/llm_confirmation.py", "src/cgpsn/sim_clearance.py", "src/cgpsn/active_navigation.py",
    "src/cgpsn/planner.py", "src/cgpsn/motion.py", "src/cgpsn/navigation_map.py",
)]
FLAGS = ["--active-stop", "--multiview-observation", "--first-step-skills", "--first-step-max-m", "1",
         "--adaptive-bootstrap-scan", "--bounded-unknown-probes", "--use-target-image",
         "--vertical-search-skill", "--vertical-max-step", ".5", "--progress-recovery-skill",
         "--llm-visual-grounding", "--target-altitude-approach", "--capture-grounding-views", "10"]
BEIJING = ZoneInfo("Asia/Shanghai")


def read(path):
    return json.loads(path.read_text())


def manifest_ids(manifest):
    return list(map(str, manifest.get("task_ids") or [task["episode_id"] for task in manifest.get("tasks", [])]))


def freeze(run, previous, seed, gpus, *, fresh_high_max_distance_m=10., extra_history=(),
           egocentric_graph=False, layered_grid=False):
    if (run / "manifest.json").exists():
        raise SystemExit("Existing manifest is frozen")
    if len(gpus) != len(set(gpus)):
        raise SystemExit("Worker GPUs must be distinct")
    if not read(previous.parent / "summary.json")["scores_are_final"]:
        raise SystemExit("Previous batch is not final")
    previous_ids = set(manifest_ids(read(previous)))
    sources = sorted((ROOT / "experiments").glob("u_mall0_*/manifest.json"))
    excluded = previous_ids | set(extra_history) | {
        task_id for path in sources for task_id in manifest_ids(read(path))}
    semantic = DATA / "SemanticOGS" / SPLIT
    official = DATA / "ImageOGS" / SPLIT
    references = {str(task["episode_id"]): task for task in load_task_file(official)}
    records = {}
    for task in load_task_file(semantic):
        start = task["start_pose"]["start_position"]
        goal = task["goal_pose"]["goal_position"]
        distance, gap = math.dist(start, goal), abs(goal[2] - start[2])
        if task["map_name"] == "U_Mall_0" and str(task["used-in-train"]) == "0" and distance > 3:
            records[str(task["episode_id"])] = (task, distance, gap)
    rng = random.Random(seed)
    samples = []
    for cohort, pool in (("repeat", previous_ids), ("fresh", records.keys() - excluded)):
        for high in (True, False):
            limit = fresh_high_max_distance_m if cohort == "fresh" and high else 10.
            eligible = sorted(task_id for task_id in pool & records.keys()
                              if (records[task_id][2] > 3) == high and records[task_id][1] <= limit)
            if len(eligible) < 5:
                raise SystemExit(f"Not enough {cohort} tasks in height stratum {high}")
            samples.extend((task_id, cohort) for task_id in rng.sample(eligible, 5))
    rng.shuffle(samples)
    tasks, catalog = [], []
    for task_id, cohort in samples:
        task, distance, gap = records[task_id]
        ref = references[task_id]
        if any(task[key] != ref[key] for key in ("map_name", "start_pose", "goal_pose", "goal_object_name", "category")):
            raise SystemExit(f"Reference task mismatch: {task_id}")
        image = (official.parent / ref["image"]).resolve(strict=True)
        if not image.is_relative_to(official.parent.resolve()):
            raise SystemExit(f"Invalid reference path: {task_id}")
        with Image.open(image) as picture:
            picture.verify()
        tasks.append({**task, "target_image": str(image)})
        catalog.append(dict(episode_id=task_id, cohort=cohort, category=task["category"],
                            stratum="height_gt3" if gap > 3 else "height_le3", start_distance_m=distance,
                            start_height_gap_m=gap, image_sha256=sha(image)))
    ids = [task["episode_id"] for task in catalog]
    workers = [dict(worker=index, gpu=gpu, task_ids=ids[index::len(gpus)]) for index, gpu in enumerate(gpus)]
    run.mkdir(parents=True, exist_ok=True)
    save(run / "tasks.json", tasks)
    for worker in workers:
        save(run / f"worker_{worker['worker']}.json", {"task_ids": worker["task_ids"]})
    model = read(CONFIG)["model"]
    paths = [*SOURCES, ROOT / "src/cgpsn/agent.py", semantic, official, SCENE, run / "tasks.json",
             *(run / f"worker_{worker['worker']}.json" for worker in workers)]
    if layered_grid:
        paths.extend(ROOT / path for path in ("src/cgpsn/layered_grid.py", "src/cgpsn/sim_routes.py",
                                              "src/conceptgraphs_uav/free_space_map.py"))
    save(run / "manifest.json", dict(created_at_beijing=datetime.now(BEIJING).isoformat(), map="U_Mall_0",
         previous_manifest=str(previous), previous_manifest_sha256=sha(previous), seed=seed,
         exclusion_sources=[str(path.relative_to(ROOT)) for path in sources], excluded_ids=sorted(excluded),
         task_ids=ids, tasks=catalog, workers=workers, planned=20, action_budget=100, max_decisions=100,
         fresh_high_max_distance_m=fresh_high_max_distance_m,
         success_radius_m=3., model=model, model_config_sha256=sha(CONFIG),
         flags=[*FLAGS, *(["--egocentric-graph"] if egocentric_graph else []), *(["--layered-grid"] if layered_grid else [])],
         source_sha256={str(path): sha(path) for path in paths}))


def check(run, index):
    manifest = read(run / "manifest.json")
    if sha(CONFIG) != manifest["model_config_sha256"]:
        raise SystemExit("Model configuration differs from the frozen manifest")
    for name, expected in manifest["source_sha256"].items():
        if sha(Path(name)) != expected:
            raise SystemExit(f"Frozen input changed: {name}")
    worker = manifest["workers"][index]
    print(worker["gpu"])
    print(manifest["action_budget"])
    print(manifest["max_decisions"])
    print(*manifest["flags"], sep="\n")


def record(task, path, manifest):
    episode = read(path)
    config, policy = episode["pilot_run_configuration"], episode["motion_policy"]
    assert str(episode["task_id"]) == task["episode_id"]
    assert config["first_step_max_m"] == 1. and config["vertical_max_step_m"] == .5
    assert config["target_altitude_approach"] and config["active_stop"] and config["llm_visual_grounding"]
    assert config["model_config_sha256"] == manifest["model_config_sha256"]
    assert config.get("layered_grid", False) == ("--layered-grid" in manifest["flags"])
    assert config.get("egocentric_graph", False) == ("--egocentric-graph" in manifest["flags"])
    assert policy["horizontal_depth_gate_enabled"] and policy["sweep_guard_enabled"]
    assert policy["target_image_sha256"] == task["image_sha256"]
    trace, outcome = episode["action_trace"], episode["evaluation"]
    assert len(trace) == episode["action_count"] <= manifest["action_budget"]
    distances = [(0, task["start_distance_m"]), *((entry["index"], entry["distance_to_goal"]) for entry in trace
                 if entry.get("distance_to_goal") is not None)]
    final = episode["simulator_feedback"]["distance_to_goal"]
    stop = bool(trace and trace[-1]["action"] == "stop")
    radius = manifest["success_radius_m"]
    assert outcome["task_success"] == (stop and final <= radius and not outcome["collision"])
    horizontal = [entry["step_size"] for entry in trace if entry["action"] in ("forward", "left", "right", "backward")]
    vertical = [entry for entry in trace if entry["action"] in ("ascend", "descend")]
    return dict(task_id=task["episode_id"], cohort=task["cohort"], stratum=task["stratum"],
                SR=int(outcome["task_success"]), OSR=int(outcome["oracle_success_ever"]), CR=int(outcome["collision"]),
                FSR=int(outcome["oracle_success_ever"]) - int(outcome["task_success"]), DTS_m=final,
                closest_m=min(final, *(distance for _, distance in distances)),
                first_in_radius=next((index for index, distance in distances if distance <= radius), None),
                outside_stop=int(stop and final > radius), actions=len(trace), horizontal_steps=len(horizontal),
                horizontal_half_m=sum(step >= .5 for step in horizontal), horizontal_1m=sum(step >= .999 for step in horizontal),
                horizontal_m=sum(horizontal), vertical_steps=len(vertical),
                altitude_progress=sum(entry.get("reason") == "height_progress"
                                      for entry in episode.get("target_altitude_approach_audit", [])),
                termination=outcome["termination_reason"])


def aggregate(rows, planned):
    means = {key: fmean(row[key] for row in rows) for key in ("SR", "OSR", "CR", "FSR", "DTS_m", "closest_m", "actions")} if rows else None
    total = {key: sum(row[key] for row in rows) for key in ("SR", "OSR", "CR", "outside_stop", "horizontal_steps",
             "horizontal_half_m", "horizontal_1m", "horizontal_m", "vertical_steps", "altitude_progress")}
    hits = [row["first_in_radius"] for row in rows if row["first_in_radius"] is not None]
    return dict(planned=planned, completed=len(rows), means=means, totals=total,
                mean_first_in_radius_step=fmean(hits) if hits else None)


def report(run):
    manifest = read(run / "manifest.json")
    catalog = {task["episode_id"]: task for task in manifest["tasks"]}
    rows, pending = [], []
    for worker in manifest["workers"]:
        for task_id in worker["task_ids"]:
            path = run / f"w{worker['worker']}" / f"episode_{task_id}.json"
            if path.exists():
                rows.append(record(catalog[task_id], path, manifest))
            else:
                pending.append(task_id)
    summary = dict(updated_at_beijing=datetime.now(BEIJING).isoformat(), scores_are_final=not pending,
                   pending_ids=pending, overall=aggregate(rows, manifest["planned"]),
                   by_cohort={cohort: aggregate([row for row in rows if row["cohort"] == cohort], 10)
                              for cohort in ("repeat", "fresh")},
                   by_height={stratum: aggregate([row for row in rows if row["stratum"] == stratum], 10)
                              for stratum in ("height_gt3", "height_le3")})
    if rows:
        with NamedTemporaryFile("w", dir=run, delete=False) as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        Path(handle.name).replace(run / "results.csv")
    save(run / "summary.json", summary)
    print(f"{len(rows)}/{manifest['planned']} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check", "report"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--seed", type=int, default=2026111903)
    parser.add_argument("--gpus", nargs="+", type=int, default=[4, 3, 1])
    parser.add_argument("--worker", type=int, default=0)
    parser.add_argument("--layered-grid", action="store_true")
    parser.add_argument("--egocentric-graph", action="store_true", help="freeze with the UAV-relative graph format")
    args = parser.parse_args()
    if args.mode == "freeze":
        if args.previous is None:
            parser.error("freeze requires --previous")
        freeze(args.run.resolve(), args.previous.resolve(), args.seed, args.gpus,
               egocentric_graph=args.egocentric_graph, layered_grid=args.layered_grid)
    elif args.mode == "check":
        check(args.run.resolve(), args.worker)
    else:
        report(args.run.resolve())


if __name__ == "__main__":
    main()
