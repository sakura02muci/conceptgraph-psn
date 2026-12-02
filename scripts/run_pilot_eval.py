#!/usr/bin/env python3
"""Run a resumable fixed-task evaluation with a per-episode action budget."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cgpsn.sim_options import add_simulation_options, validate_llm_visual_grounding

try:
    from scripts.run_metadata import collect_run_provenance, sha256_file
except ModuleNotFoundError:  # direct ``python scripts/run_pilot_eval.py`` execution
    from run_metadata import collect_run_provenance, sha256_file

DEFAULT_RUNNER_PYTHON = Path(sys.executable)
RUNNER = ROOT / "scripts/run_sim_smoke.py"
DEFAULT_TASKS = Path(os.environ.get("CGPSN_TASK_FILE", "/DATA/DATANAS1/AerialDojo/SemanticOGS/ID_TESTS/1_BaseTasks/N_Island_0_B_Test/Task.json"))
DEFAULT_MANIFEST = ROOT / "benchmarks/pilot_task_ids.json"


def _termination_reason(result: dict[str, Any]) -> str:
    """Return simulator reason, with an auditable label for planner exits."""
    feedback = result.get("simulator_feedback", {})
    reason = str(feedback.get("termination_reason") or "")
    if reason:
        return reason
    decisions = result.get("decisions") or []
    if decisions and decisions[-1].get("skill") == "return_or_finish":
        return "planner_finish"
    if len(decisions) >= int(result.get("decision_budget", 12)) + 1:
        return "decision_budget"
    return "unknown"


def _matches_run_configuration(result: dict[str, Any], task_id: str,
                               configuration: dict[str, Any]) -> bool:
    """Only reuse episodes produced with the exact requested settings."""
    return (str(result.get("task_id")) == task_id
            and result.get("pilot_run_configuration", result.get("run_configuration")) == configuration)


def _classify_runner_failure(log_path: Path) -> str:
    """Separate recognizable environment/service failures from other runner errors."""
    try:
        log = log_path.read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return "unclassified"
    infrastructure_markers = (
        "connectionrefusederror", "connection refused", "failed to connect",
        "could not connect", "timed out", "timeout", "permissionerror",
        "permission denied", "huggingface_hub", "hf_hub_offline",
        "cuda out of memory", "address already in use", "no route to host",
        "llm connection failed", "llm http error 5", "llm http error 401",
        "llm http error 402", "llm http error 403", "llm http error 429",
    )
    if any(marker in log for marker in infrastructure_markers):
        return "infrastructure"
    return "runner_error"


def _failure_summary(error_path: Path) -> dict[str, Any]:
    """Summarize failed launch attempts separately from completed task outcomes."""
    events: list[dict[str, Any]] = []
    if error_path.is_file():
        for line in error_path.read_text(encoding="utf-8", errors="replace").splitlines():
            try:
                event = json.loads(line)
            except (TypeError, ValueError):
                continue
            if isinstance(event, dict):
                events.append(event)
    categories = [str(event.get("failure_category", "unclassified")) for event in events]
    return {
        "failed_attempt_count": len(events),
        "infrastructure_failure_attempt_count": categories.count("infrastructure"),
        "runner_error_attempt_count": categories.count("runner_error"),
        "unclassified_failure_attempt_count": categories.count("unclassified"),
        "failed_attempt_task_ids": [str(event.get("task_id", "")) for event in events],
    }


def _model_transport_failed(log_path: Path) -> bool:
    """Retry infrastructure interruptions, never semantic navigation outcomes."""
    try:
        log = log_path.read_text(encoding="utf-8", errors="replace").lower()
    except OSError:
        return False
    return ("llm connection failed" in log or "llm http error 5" in log)


def _action_counts(result: dict[str, Any]) -> tuple[int, int]:
    """Count rotations and translations from an episode audit record."""
    trace = result.get("action_trace") or []
    actions = [str(item.get("action", "")) for item in trace if isinstance(item, dict)]
    if not actions:
        actions = [str(item) for item in result.get("actions", [])]
    turns = sum(action in {"rotl", "rotr", "turnleft", "turnright"} for action in actions)
    translations = sum(action in {"forward", "moveforward", "left", "right",
                                  "moveleft", "moveright", "ascend", "descend",
                                  "moveup", "movedown"} for action in actions)
    return turns, translations


def _attach_failure_summary(summary: dict[str, Any], error_path: Path) -> dict[str, Any]:
    summary.update(_failure_summary(error_path))
    return summary


def _summarize(rows: list[dict[str, Any]], *, budget: int,
               max_decisions: int | None = None) -> dict[str, Any]:
    count = len(rows)
    if not count:
        return {"episodes": 0, "action_budget_per_episode": budget}
    def rate(key: str) -> float:
        return sum(bool(row.get(key)) for row in rows) / count

    distances = [float(row["distance_to_goal"]) for row in rows
                 if row.get("distance_to_goal") is not None]
    actions = [int(row.get("action_count", 0)) for row in rows]
    turns = [int(row.get("turn_action_count", 0)) for row in rows]
    translations = [int(row.get("translation_action_count", 0)) for row in rows]
    paths = [float(row["path_length_m"]) for row in rows
             if row.get("path_length_m") is not None]
    return {
        "episodes": count,
        "action_budget_per_episode": budget,
        "max_decisions_per_episode": max_decisions,
        "task_success_rate": rate("task_success"),
        "oracle_success_rate": rate("oracle_success"),
        "collision_rate": rate("collision"),
        "mean_action_count": sum(actions) / count,
        "mean_turn_action_count": sum(turns) / count,
        "mean_translation_action_count": sum(translations) / count,
        "turn_action_fraction": sum(turns) / max(1, sum(actions)),
        "mean_path_length_m": sum(paths) / len(paths) if paths else None,
        "mean_final_distance_to_goal_m": sum(distances) / len(distances) if distances else None,
        "termination_reasons": {
            reason: sum(row.get("termination_reason") == reason for row in rows)
            for reason in sorted({str(row.get("termination_reason", "")) for row in rows})
        },
        "task_ids": [str(row.get("task_id", "")) for row in rows],
        "interpretation": (
            "pilot result for the configured manifest; report denominators and "
            "infrastructure failures separately; not a powered or generalizable benchmark"
        ),
    }


def _episode_row(task_id: str, result: dict[str, Any], result_path: Path) -> dict[str, Any]:
    feedback = result.get("simulator_feedback", {})
    turn_count, translation_count = _action_counts(result)
    return {
        "task_id": task_id,
        "task_success": bool(feedback.get("success")),
        "oracle_success": bool(feedback.get("oracle_success")),
        "collision": bool(feedback.get("collision")),
        "action_count": int(result.get("action_count", 0)),
        "turn_action_count": turn_count,
        "translation_action_count": translation_count,
        "path_length_m": feedback.get("move_distance"),
        "distance_to_goal": feedback.get("distance_to_goal"),
        "termination_reason": _termination_reason(result),
        "result_file": result_path.name,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--task-file", type=Path, default=DEFAULT_TASKS)
    parser.add_argument("--python", type=Path, default=DEFAULT_RUNNER_PYTHON)
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model.local.json")
    tuned = "--tuned-policy" in sys.argv
    parser.add_argument("--tuned-policy", action="store_true", help="run the historical tuned policy")
    if tuned:
        add_simulation_options(parser)
    else:
        from cgpsn.seed_runner import add_seed_options
        add_seed_options(parser)
    parser.add_argument("--action-budget", type=int, default=100)
    parser.add_argument("--model-outage-retries", type=int, default=0,
                        help="bounded fresh attempts after model transport interrupts an episode")
    if tuned:
        parser.add_argument("--vertical-probe-moves", type=int,
                            help="override bounded vertical confirmation probes; 0 disables them")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments" / ("pilot100_20261022" if tuned else "seed_pilot"))
    parser.add_argument("--rerun", action="store_true", help="rerun IDs even if a result already exists")
    if tuned:
        parser.add_argument("--online-hf", action="store_true", help="allow Hugging Face network access")
    args = parser.parse_args()
    if tuned:
        validate_llm_visual_grounding(parser, args)

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    task_ids = [str(value) for value in manifest["task_ids"]]
    if not task_ids or len(task_ids) != len(set(task_ids)):
        raise SystemExit("manifest task_ids must be non-empty and unique")
    task_rows = json.loads(args.task_file.read_text(encoding="utf-8"))
    available = {str(item.get("episode_id", item.get("task_id", ""))) for item in task_rows}
    missing = [task_id for task_id in task_ids if task_id not in available]
    if missing:
        raise SystemExit(f"manifest IDs missing from task file: {', '.join(missing)}")
    if args.action_budget <= 0 or args.max_decisions <= 0:
        raise SystemExit("action budget and max decisions must be positive")
    if args.sim_connect_timeout <= 0:
        raise SystemExit("--sim-connect-timeout must be positive")
    if not 0 <= args.model_outage_retries <= 3:
        raise SystemExit("--model-outage-retries must be in [0, 3]")
    if tuned:
        if not 0.0 <= args.collision_penalty <= 1.0:
            raise SystemExit("--collision-penalty must be in [0, 1]")
        if not 0 <= args.max_reobservations <= 12:
            raise SystemExit("--max-reobservations must be in [0, 12]")
        if not 0.0 < args.confirm_max_forward_step <= 1.0:
            raise SystemExit("--confirm-max-forward-step must be in (0, 1]")
        if not 0.0 < args.weak_confirm_max_forward_step <= 1.0:
            raise SystemExit("--weak-confirm-max-forward-step must be in (0, 1]")
        if not 0.0 <= args.explore_clearance_reserve <= 10.0:
            raise SystemExit("--explore-clearance-reserve must be in [0, 10]")
        if not 0.0 <= args.confirm_clearance_reserve <= 10.0:
            raise SystemExit("--confirm-clearance-reserve must be in [0, 10]")
        if not 0.0 <= args.vertical_clearance_reserve <= 10.0:
            raise SystemExit("--vertical-clearance-reserve must be in [0, 10]")
        if not 0.0 < args.vertical_max_step <= 0.5:
            raise SystemExit("--vertical-max-step must be in (0, 0.5]")
        if not 0.0 < args.max_exploration_distance <= 100.0:
            raise SystemExit("--max-exploration-distance must be in (0, 100]")
        if args.min_confirm_observations < 1:
            raise SystemExit("--min-confirm-observations must be positive")
        if not 0.0 <= args.single_view_confirm_confidence <= 1.0:
            raise SystemExit("--single-view-confirm-confidence must be in [0, 1]")
        if not 0.1 <= args.local_map_resolution <= 2.0:
            raise SystemExit("--local-map-resolution must be in [0.1, 2]")
        if not 1.0 <= args.local_map_max_range <= 65.0:
            raise SystemExit("--local-map-max-range must be in [1, 65]")
        if not 0.1 <= args.local_map_body_radius <= 3.0:
            raise SystemExit("--local-map-body-radius must be in [0.1, 3]")
        if not 0.1 <= args.sweep_body_radius <= 3.0:
            raise SystemExit("--sweep-body-radius must be in [0.1, 3]")
        if not .1 <= args.horizontal_body_half_height <= 1.0:
            raise SystemExit("--horizontal-body-half-height must be in [0.1, 1]")
        if not 0.1 <= args.local_map_max_snap <= 10.0:
            raise SystemExit("--local-map-max-snap must be in [0.1, 10]")
        if not 0.5 <= args.local_map_max_path <= 50.0:
            raise SystemExit("--local-map-max-path must be in [0.5, 50]")
    if not args.python.is_file():
        raise SystemExit(f"runner Python does not exist: {args.python}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    provenance = (collect_run_provenance(ROOT, use_detector=False) if not tuned or args.llm_visual_grounding
                  else collect_run_provenance(ROOT))
    provenance_path = args.output_dir / "run_provenance.json"
    run_configuration = {
        "task_file": str(args.task_file.resolve()),
        "task_file_sha256": sha256_file(args.task_file),
        "model_config": str(args.model_config.resolve()),
        "model_config_sha256": sha256_file(args.model_config),
        "manifest_sha256": sha256_file(args.manifest),
        "action_budget_per_episode": args.action_budget,
        "max_decisions": args.max_decisions,
        "model_outage_retries": args.model_outage_retries,
        **({"policy": "evolution_seed"} if not tuned else {}),
        "server_port": args.server_port,
        "gpu_id": args.gpu_id,
        "sim_connect_timeout": args.sim_connect_timeout,
        "reuse_existing_scenes": args.reuse_existing_scenes,
        "target_image_root": str(args.target_image_root.resolve()),
        **provenance,
    }
    if tuned:
        run_configuration.update({
            "collision_penalty": args.collision_penalty,
            "online_reward_feedback_enabled": not args.disable_online_reward_feedback,
            "device": args.device,
            "use_target_image": args.use_target_image,
            "target_clip_root": str(args.target_clip_root.resolve()),
            "multiview_observation": args.multiview_observation,
            "multiview_detection": args.multiview_detection,
            "vertical_probe_moves": args.vertical_probe_moves,
            "max_reobservations": args.max_reobservations,
            "disable_horizontal_depth_gate": args.disable_horizontal_depth_gate,
            "disable_sweep_guard": args.disable_sweep_guard,
            "bounded_unknown_probes": args.bounded_unknown_probes,
            "no_graph_memory": args.no_graph_memory,
            **({"egocentric_graph": True} if args.egocentric_graph else {}),
            **({"layered_grid": True} if args.layered_grid else {}),
            "first_step_skills": args.first_step_skills,
            **({"first_step_max_m": args.first_step_max_m} if args.first_step_max_m != .25 else {}),
            **({"llm_visual_grounding": True, "llm_confirmation": "verify_before_approach",
                "capture_grounding_views": args.capture_grounding_views,
                "adaptive_grounding_down": args.adaptive_grounding_down,
                "target_reacquisition": args.target_reacquisition} if args.llm_visual_grounding else {}),
            **({"target_altitude_approach": True} if args.target_altitude_approach else {}),
            "vertical_search_skill": args.vertical_search_skill,
            "progress_recovery_skill": args.progress_recovery_skill,
            "up_camera": args.up_camera,
            "active_stop": args.active_stop,
            "adaptive_bootstrap_scan": args.adaptive_bootstrap_scan,
            "confirm_max_forward_step_m": args.confirm_max_forward_step,
            "weak_confirm_max_forward_step_m": args.weak_confirm_max_forward_step,
            "explore_clearance_reserve_m": args.explore_clearance_reserve,
            "confirm_clearance_reserve_m": args.confirm_clearance_reserve,
            "vertical_clearance_reserve_m": args.vertical_clearance_reserve,
            "vertical_max_step_m": args.vertical_max_step,
            "max_exploration_distance_m": args.max_exploration_distance,
            "min_confirm_observations": args.min_confirm_observations,
            "single_view_confirm_confidence": args.single_view_confirm_confidence,
            "local_map_resolution_m": args.local_map_resolution,
            "local_map_max_range_m": args.local_map_max_range,
            "local_map_body_radius_m": args.local_map_body_radius,
            "sweep_body_radius_m": args.sweep_body_radius,
            "horizontal_body_half_height_m": args.horizontal_body_half_height,
            "local_map_max_snap_m": args.local_map_max_snap,
            "local_map_max_path_m": args.local_map_max_path,
        })
    provenance_path.write_text(json.dumps({
        **provenance, "pilot_run_configuration": run_configuration,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    summary_path = args.output_dir / "summary.json"
    error_path = args.output_dir / "errors.jsonl"
    rows: list[dict[str, Any]] = []
    for task_id in task_ids:
        result_path = args.output_dir / f"episode_{task_id}.json"
        log_path = args.output_dir / f"episode_{task_id}.log"
        if result_path.exists() and not args.rerun:
            try:
                existing = json.loads(result_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, TypeError):
                raise SystemExit(
                    f"existing result is unreadable: {result_path}; use a new output-dir "
                    "or --rerun to replace it"
                )
            if not _matches_run_configuration(existing, task_id, run_configuration):
                raise SystemExit(
                    f"existing result has different or missing run configuration: {result_path}; "
                    "use a new output-dir or --rerun to replace it"
                )
            rows.append(_episode_row(task_id, existing, result_path))
            print(f"[{task_id}] resume existing result", flush=True)
            continue
        if log_path.exists() and not args.rerun:
            raise SystemExit(
                f"an incomplete episode log already exists: {log_path}; use a new output-dir "
                "or --rerun to replace it"
            )

        command = [
            str(args.python), str(RUNNER),
            "--task-file", str(args.task_file), "--task-id", task_id,
            "--model-config", str(args.model_config),
            "--provenance-json", str(provenance_path),
            "--server-port", str(args.server_port), "--gpu-id", str(args.gpu_id),
            "--sim-connect-timeout", str(args.sim_connect_timeout),
            *( ["--reuse-existing-scenes"] if args.reuse_existing_scenes else [] ),
            "--max-actions", str(args.action_budget), "--max-decisions", str(args.max_decisions),
        ]
        if tuned:
            command.extend([
                "--tuned-policy", "--scene-config", provenance["scene_config_path"],
                "--manifest-sha256", run_configuration["manifest_sha256"],
                "--collision-penalty", str(args.collision_penalty),
                *( ["--disable-online-reward-feedback"] if args.disable_online_reward_feedback else [] ),
                "--confirm-max-forward-step", str(args.confirm_max_forward_step),
                "--weak-confirm-max-forward-step", str(args.weak_confirm_max_forward_step),
                "--explore-clearance-reserve", str(args.explore_clearance_reserve),
                "--confirm-clearance-reserve", str(args.confirm_clearance_reserve),
                "--vertical-clearance-reserve", str(args.vertical_clearance_reserve),
                "--vertical-max-step", str(args.vertical_max_step),
                "--max-exploration-distance", str(args.max_exploration_distance),
                "--min-confirm-observations", str(args.min_confirm_observations),
                "--single-view-confirm-confidence", str(args.single_view_confirm_confidence),
                "--local-map-resolution", str(args.local_map_resolution),
                "--local-map-max-range", str(args.local_map_max_range),
                "--local-map-body-radius", str(args.local_map_body_radius),
                "--sweep-body-radius", str(args.sweep_body_radius),
                "--horizontal-body-half-height", str(args.horizontal_body_half_height),
                "--local-map-max-snap", str(args.local_map_max_snap),
                "--local-map-max-path", str(args.local_map_max_path),
                "--device", args.device,
                *( ["--use-target-image", "--target-image-root", str(args.target_image_root),
                    "--target-clip-root", str(args.target_clip_root)]
                   if args.use_target_image else [] ),
                *( ["--multiview-observation"] if args.multiview_observation else [] ),
                *( ["--multiview-detection"] if args.multiview_detection else [] ),
                *( ["--vertical-probe-moves", str(args.vertical_probe_moves)]
                   if args.vertical_probe_moves is not None else [] ),
                "--max-reobservations", str(args.max_reobservations),
                *( ["--disable-horizontal-depth-gate"] if args.disable_horizontal_depth_gate else [] ),
                *( ["--disable-sweep-guard"] if args.disable_sweep_guard else [] ),
                *( ["--bounded-unknown-probes"] if args.bounded_unknown_probes else [] ),
                *( ["--no-graph-memory"] if args.no_graph_memory else [] ),
                *(["--egocentric-graph"] if args.egocentric_graph else []),
                *(["--layered-grid"] if args.layered_grid else []),
                *(["--first-step-skills"] if args.first_step_skills else []),
                "--first-step-max-m", str(args.first_step_max_m),
                *(["--llm-visual-grounding"] if args.llm_visual_grounding else []),
                *(["--adaptive-grounding-down"] if args.adaptive_grounding_down else []),
                *(["--target-reacquisition"] if args.target_reacquisition else []),
                *(["--target-altitude-approach"] if args.target_altitude_approach else []),
                *(["--capture-grounding-views", str(args.capture_grounding_views)] if args.capture_grounding_views else []),
                *(["--vertical-search-skill"] if args.vertical_search_skill else []),
                *(["--progress-recovery-skill"] if args.progress_recovery_skill else []),
                *(["--up-camera"] if args.up_camera else []),
                *(["--active-stop"] if args.active_stop else []),
                *( ["--adaptive-bootstrap-scan"] if args.adaptive_bootstrap_scan else [] ),
            ])
        else:
            command.extend(["--target-image-root", str(args.target_image_root)])
        command.extend(["--output", str(result_path)])
        env = os.environ.copy()
        if tuned and not args.online_hf:
            env.setdefault("HF_HUB_OFFLINE", "1")
            env.setdefault("TRANSFORMERS_OFFLINE", "1")
        started = time.monotonic()
        print(f"[{task_id}] starting, budget={args.action_budget}", flush=True)
        for attempt in range(1, args.model_outage_retries + 2):
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(command, cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, check=False)
            if completed.returncode == 0 and result_path.exists():
                break
            retry = (attempt <= args.model_outage_retries
                     and _model_transport_failed(log_path))
            saved_log = log_path
            if retry:
                saved_log = log_path.with_name(f"episode_{task_id}.attempt_{attempt}.log")
                log_path.replace(saved_log)
            error = {"task_id": task_id, "returncode": completed.returncode,
                     "attempt": attempt,
                     "elapsed_seconds": round(time.monotonic() - started, 2),
                     "log_file": saved_log.name,
                     "failure_category": _classify_runner_failure(saved_log)}
            with error_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(error) + "\n")
            if not retry:
                break
            print(f"[{task_id}] RETRY after model outage; saved {saved_log.name}", flush=True)
            time.sleep(15.)
        elapsed = round(time.monotonic() - started, 2)
        if completed.returncode != 0 or not result_path.exists():
            print(f"[{task_id}] FAILED rc={completed.returncode}; see {log_path}", flush=True)
            continue
        result = json.loads(result_path.read_text(encoding="utf-8"))
        row = _episode_row(task_id, result, result_path)
        row["elapsed_seconds"] = elapsed
        rows.append(row)
        summary = _summarize(rows, budget=args.action_budget,
                             max_decisions=args.max_decisions)
        summary["completed_task_count"] = len(rows)
        summary["planned_task_count"] = len(task_ids)
        summary["failed_task_count"] = len(task_ids) - len(rows)
        _attach_failure_summary(summary, error_path)
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                                encoding="utf-8")
        print(json.dumps(row, ensure_ascii=False), flush=True)

    summary = _summarize(rows, budget=args.action_budget,
                         max_decisions=args.max_decisions)
    summary["completed_task_count"] = len(rows)
    summary["planned_task_count"] = len(task_ids)
    summary["failed_task_count"] = len(task_ids) - len(rows)
    _attach_failure_summary(summary, error_path)
    summary["manifest"] = str(args.manifest)
    summary["model_config"] = str(args.model_config)
    summary["results_directory"] = str(args.output_dir)
    if tuned:
        summary["confirm_max_forward_step_m"] = args.confirm_max_forward_step
        summary["weak_confirm_max_forward_step_m"] = args.weak_confirm_max_forward_step
        summary["explore_clearance_reserve_m"] = args.explore_clearance_reserve
        summary["confirm_clearance_reserve_m"] = args.confirm_clearance_reserve
        summary["vertical_clearance_reserve_m"] = args.vertical_clearance_reserve
        summary["vertical_max_step_m"] = args.vertical_max_step
        summary["max_exploration_distance_m"] = args.max_exploration_distance
        summary["min_confirm_observations"] = args.min_confirm_observations
        summary["single_view_confirm_confidence"] = args.single_view_confirm_confidence
        summary["local_map_resolution_m"] = args.local_map_resolution
        summary["local_map_max_range_m"] = args.local_map_max_range
        summary["local_map_body_radius_m"] = args.local_map_body_radius
        summary["sweep_body_radius_m"] = args.sweep_body_radius
        summary["local_map_max_snap_m"] = args.local_map_max_snap
        summary["local_map_max_path_m"] = args.local_map_max_path
        summary["multiview_observation"] = args.multiview_observation
        summary["multiview_detection"] = args.multiview_detection
        summary["vertical_probe_moves"] = args.vertical_probe_moves
        summary["max_reobservations"] = args.max_reobservations
        summary["disable_horizontal_depth_gate"] = args.disable_horizontal_depth_gate
        summary["disable_sweep_guard"] = args.disable_sweep_guard
        summary["bounded_unknown_probes"] = args.bounded_unknown_probes
        summary["use_target_image"] = args.use_target_image
        summary["target_image_root"] = str(args.target_image_root)
        summary["target_clip_root"] = str(args.target_clip_root)
    summary["run_configuration"] = run_configuration
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n",
                            encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if len(rows) == len(task_ids) else 1


if __name__ == "__main__":
    raise SystemExit(main())
