"""CLI and AerialDojo adapter for the initial three-skill policy."""

import argparse
import json
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile, mkdtemp

from .planner import JsonLLMPlanner
from .seed_policy import SKILLS, SeedClient, run_episode
from .seed_prompts import PROMPTS
from .sim_perception import _resolve_target_image
from .task_io import load_task_file
from psn_uav.model_client import ModelClientConfig

ROOT = Path(__file__).resolve().parents[2]


def add_seed_options(parser):
    parser.add_argument("--server-port", type=int, default=35000)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--sim-connect-timeout", type=int, default=120)
    parser.add_argument("--reuse-existing-scenes", action="store_true")
    parser.add_argument("--max-decisions", type=int, default=100)
    parser.add_argument("--target-image-root", type=Path, default=Path.home() / "graphwm_assets/target_crops")


def main():
    try:
        from scripts.run_metadata import collect_run_provenance, sha256_file
    except ModuleNotFoundError:
        from run_metadata import collect_run_provenance, sha256_file

    parser = argparse.ArgumentParser(description="Run the three-skill evolution seed in AerialDojo.")
    add_seed_options(parser)
    parser.add_argument("--task-file", type=Path)
    parser.add_argument("--task-id")
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model.local.json")
    parser.add_argument("--output", type=Path, default=ROOT / "experiments/seed_episode.json")
    parser.add_argument("--max-actions", type=int, default=100)
    parser.add_argument("--show-prompts", action="store_true")
    parser.add_argument("--provenance-json", type=Path)
    args = parser.parse_args()
    if args.show_prompts:
        print(json.dumps({"skills": SKILLS, "system_prompts": PROMPTS}, indent=2))
        return
    if not args.task_file or min(args.max_actions, args.max_decisions, args.sim_connect_timeout) < 1:
        parser.error("provide --task-file and positive budgets and timeout")
    tasks = load_task_file(args.task_file)
    if args.task_id is not None:
        tasks = [t for t in tasks if str(t.get("episode_id", t.get("task_id"))) == args.task_id]
    if not tasks:
        parser.error("task not found")
    task = tasks[0]
    task_text = task.get("description") or task.get("task")
    if not task_text:
        parser.error("task has no public description")
    path = _resolve_target_image(task, args.target_image_root)
    reference = JsonLLMPlanner._image_payload(path.read_bytes()) if path else None
    if reference is None:
        parser.error("task requires a readable public target image")
    provenance = (json.loads(args.provenance_json.read_text()) if args.provenance_json
                  else collect_run_provenance(ROOT, use_detector=False))
    if sha256_file(Path(provenance["scene_config_path"])) != provenance["scene_config_sha256"]:
        parser.error("scene configuration differs from preflight")
    model_config = ModelClientConfig.from_json(args.model_config)
    audit_root = args.output.parent / "model_trace" / args.output.stem
    audit_root.mkdir(parents=True, exist_ok=True)
    audit_dir = Path(mkdtemp(dir=audit_root))
    model = SeedClient(model_config, audit_dir)
    sys.path.insert(0, os.environ.get("CGPSN_AERIALDOJO_SOURCE", "/DATA/DATANAS1/AerialDojo/AerialDojo"))
    from AerialDojo.env_uav import SimpleUAVEnv, UAVEnvConfig
    config = UAVEnvConfig(server_host="127.0.0.1", server_port=args.server_port, gpu_id=args.gpu_id,
                          connect_timeout=args.sim_connect_timeout, reuse_existing_scenes=args.reuse_existing_scenes,
                          batch_size=1, max_steps=args.max_actions, success_distance=3., cameras=("0", "1", "2", "3"),
                          motion_mode="teleport", rgb_mode="png", depth_mode="float32_m", terminate_on_success=False,
                          scene_config_name="scene_collision.jsonc", teleport_settle_seconds=.15)
    env = SimpleUAVEnv(tasks=[task], config=config)
    try:
        result = run_episode(env, model, task, task_text, task.get("category") or task_text, reference,
                             max_actions=args.max_actions, max_decisions=args.max_decisions)
    finally:
        env.close(close_scenes=False)
    result.update(model=model.config.model, provenance=provenance, task=task_text,
                  model_trace=str(audit_dir.relative_to(args.output.parent)),
                  target_image_sha256=sha256_file(path), target_image_path=str(path))
    if "pilot_run_configuration" in provenance:
        result["pilot_run_configuration"] = provenance["pilot_run_configuration"]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as f:
        json.dump(result, f, ensure_ascii=False, allow_nan=False, indent=2)
    Path(f.name).replace(args.output)
    print(json.dumps(result["evaluation"]), args.output)
