"""Freeze and report a 100-episode latest-policy-only U_Mall_0 evaluation."""

import argparse
import csv
from datetime import datetime
import math
from pathlib import Path
import random
from statistics import fmean
from tempfile import NamedTemporaryFile
from zoneinfo import ZoneInfo

import run_mall_latest20 as base


ROOT = base.ROOT
CONFIG = base.CONFIG
BEIJING = ZoneInfo("Asia/Shanghai")
SOURCES = [ROOT / "scripts/run_mall_latest100.py", *base.SOURCES]


def read(path):
    return base.read(path)


def manifest_ids(manifest):
    return base.manifest_ids(manifest)


def freeze(run, previous, seed, gpus, repeat_gt3, repeat_le3, fresh_gt3, fresh_le3):
    if (run / "manifest.json").exists():
        raise SystemExit("Existing manifest is frozen")
    if len(gpus) != len(set(gpus)):
        raise SystemExit("Worker GPUs must be distinct")
    sample_sizes = {
        ("repeat", True): repeat_gt3,
        ("repeat", False): repeat_le3,
        ("fresh", True): fresh_gt3,
        ("fresh", False): fresh_le3,
    }
    if any(size < 1 for size in sample_sizes.values()):
        raise SystemExit("Cohort sample sizes must be positive")
    if not read(previous.parent / "summary.json")["scores_are_final"]:
        raise SystemExit("Previous batch is not final")

    previous_ids = set(manifest_ids(read(previous)))
    sources = sorted((ROOT / "experiments").glob("u_mall0_*/manifest.json"))
    excluded = previous_ids | {task_id for path in sources for task_id in manifest_ids(read(path))}
    semantic = base.DATA / "SemanticOGS" / base.SPLIT
    official = base.DATA / "ImageOGS" / base.SPLIT
    references = {str(task["episode_id"]): task for task in base.load_task_file(official)}
    records = {}
    for task in base.load_task_file(semantic):
        start = task["start_pose"]["start_position"]
        goal = task["goal_pose"]["goal_position"]
        distance, gap = math.dist(start, goal), abs(goal[2] - start[2])
        if task["map_name"] == "U_Mall_0" and str(task["used-in-train"]) == "0" and 3 < distance <= 10:
            records[str(task["episode_id"])] = (task, distance, gap)

    rng = random.Random(seed)
    samples = []
    for cohort, pool in (("repeat", previous_ids), ("fresh", records.keys() - excluded)):
        for high in (True, False):
            sample_size = sample_sizes[(cohort, high)]
            eligible = sorted(task_id for task_id in pool & records.keys()
                              if (records[task_id][2] > 3) == high)
            if len(eligible) < sample_size:
                raise SystemExit(f"Not enough {cohort} tasks in height stratum {high}: "
                                 f"need {sample_size}, found {len(eligible)}")
            samples.extend((task_id, cohort) for task_id in rng.sample(eligible, sample_size))
    rng.shuffle(samples)

    tasks, catalog = [], []
    for task_id, cohort in samples:
        task, distance, gap = records[task_id]
        ref = references[task_id]
        if any(task[key] != ref[key] for key in ("map_name", "start_pose", "goal_pose",
                                                  "goal_object_name", "category")):
            raise SystemExit(f"Reference task mismatch: {task_id}")
        image = (official.parent / ref["image"]).resolve(strict=True)
        if not image.is_relative_to(official.parent.resolve()):
            raise SystemExit(f"Invalid reference path: {task_id}")
        with base.Image.open(image) as picture:
            picture.verify()
        tasks.append({**task, "target_image": str(image)})
        catalog.append(dict(
            episode_id=task_id,
            cohort=cohort,
            category=task["category"],
            stratum="height_gt3" if gap > 3 else "height_le3",
            start_distance_m=distance,
            start_height_gap_m=gap,
            image_sha256=base.sha(image),
        ))

    ids = [task["episode_id"] for task in catalog]
    workers = [dict(worker=index, gpu=gpu, task_ids=ids[index::len(gpus)])
               for index, gpu in enumerate(gpus)]
    run.mkdir(parents=True, exist_ok=True)
    base.save(run / "tasks.json", tasks)
    for worker in workers:
        base.save(run / f"worker_{worker['worker']}.json", {"task_ids": worker["task_ids"]})

    paths = [*SOURCES, semantic, official, base.SCENE, run / "tasks.json",
             *(run / f"worker_{worker['worker']}.json" for worker in workers)]
    base.save(run / "manifest.json", dict(
        created_at_beijing=datetime.now(BEIJING).isoformat(),
        map="U_Mall_0",
        previous_manifest=str(previous),
        previous_manifest_sha256=base.sha(previous),
        seed=seed,
        exclusion_sources=[str(path.relative_to(ROOT)) for path in sources],
        excluded_ids=sorted(excluded),
        task_ids=ids,
        tasks=catalog,
        workers=workers,
        planned=len(catalog),
        cohort_counts={cohort: sum(task["cohort"] == cohort for task in catalog)
                       for cohort in ("repeat", "fresh")},
        stratum_counts={stratum: sum(task["stratum"] == stratum for task in catalog)
                        for stratum in ("height_gt3", "height_le3")},
        action_budget=100,
        max_decisions=100,
        success_radius_m=3.0,
        model=read(CONFIG)["model"],
        model_config_sha256=base.sha(CONFIG),
        flags=base.FLAGS,
        source_sha256={str(path): base.sha(path) for path in paths},
    ))


def check(run, index):
    base.check(run, index)


def aggregate(rows, planned):
    return base.aggregate(rows, planned)


def report(run):
    manifest = read(run / "manifest.json")
    catalog = {task["episode_id"]: task for task in manifest["tasks"]}
    rows, pending = [], []
    for worker in manifest["workers"]:
        for task_id in worker["task_ids"]:
            path = run / f"w{worker['worker']}" / f"episode_{task_id}.json"
            if path.exists():
                rows.append(base.record(catalog[task_id], path, manifest))
            else:
                pending.append(task_id)

    summary = dict(
        updated_at_beijing=datetime.now(BEIJING).isoformat(),
        scores_are_final=not pending,
        pending_ids=pending,
        overall=aggregate(rows, manifest["planned"]),
        by_cohort={cohort: aggregate(
            [row for row in rows if row["cohort"] == cohort],
            manifest["cohort_counts"][cohort],
        ) for cohort in ("repeat", "fresh")},
        by_height={stratum: aggregate(
            [row for row in rows if row["stratum"] == stratum],
            manifest["stratum_counts"][stratum],
        ) for stratum in ("height_gt3", "height_le3")},
    )
    if rows:
        with NamedTemporaryFile("w", dir=run, delete=False, newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        Path(handle.name).replace(run / "results.csv")
    base.save(run / "summary.json", summary)
    print(f"{len(rows)}/{manifest['planned']} complete", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("freeze", "check", "report"))
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous", type=Path)
    parser.add_argument("--seed", type=int, default=2026112001)
    parser.add_argument("--gpus", nargs="+", type=int, default=[0, 1, 2, 3, 4, 5, 6])
    parser.add_argument("--repeat-gt3", type=int, default=10)
    parser.add_argument("--repeat-le3", type=int, default=10)
    parser.add_argument("--fresh-gt3", type=int, default=22)
    parser.add_argument("--fresh-le3", type=int, default=58)
    parser.add_argument("--worker", type=int, default=0)
    args = parser.parse_args()
    if args.mode == "freeze":
        if args.previous is None:
            parser.error("freeze requires --previous")
        freeze(args.run.resolve(), args.previous.resolve(), args.seed, args.gpus,
               args.repeat_gt3, args.repeat_le3, args.fresh_gt3, args.fresh_le3)
    elif args.mode == "check":
        check(args.run.resolve(), args.worker)
    else:
        report(args.run.resolve())


if __name__ == "__main__":
    main()
