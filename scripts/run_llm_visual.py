#!/usr/bin/env python3
"""Navigate one AerialDojo task by sending camera images directly to a VLM.

This diagnostic policy does not build or query ConceptGraph. The VLM sees the
task and current RGB/depth camera images, then selects one allowlisted discrete
action. Motion remains bounded; local depth gating is configurable for ablations.
"""

from __future__ import annotations

import argparse
import base64
from dataclasses import replace
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Mapping

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psn_uav.model_client import ModelClientConfig, OpenAICompatibleClient  # noqa: E402
from cgpsn.task_io import load_task_file  # noqa: E402


ALLOWED_ACTIONS = {"forward", "left", "right", "rotl", "rotr", "stop"}
ACTION_ALIASES = {
    "move_forward": "forward", "move_left": "left", "move_right": "right",
    "moveforward": "forward", "moveleft": "left", "moveright": "right",
    "turn_left": "rotl", "rotate_left": "rotl", "turn_right": "rotr",
    "turnleft": "rotl", "turnright": "rotr",
    "rotate_right": "rotr", "continue": "forward", "done": "stop",
    "finish": "stop",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_target_image(task: Mapping[str, Any], root: Path) -> Path | None:
    raw = task.get("target_image") or task.get("goal_image")
    map_name = str(task.get("map_name") or "")
    basename = Path(str(raw)).name if raw else ""
    if not basename:
        episode_id = str(task.get("episode_id", task.get("task_id", "")))
        manifest = (Path(os.environ.get("CGPSN_TASK_IMAGE_MANIFEST_ROOT", str(root / "runtime/AerialDojo/example/TASKS/SemanticOGS/Seen/BaseTasks/Testset")))
                    / f"{map_name}_target_images.json")
        if manifest.is_file():
            rows = json.loads(manifest.read_text(encoding="utf-8"))
            row = next((x for x in rows if str(x.get("episode_id")) == episode_id), None)
            if row and row.get("target_image"):
                basename = Path(str(row["target_image"])).name
    candidates = []
    if raw:
        raw_path = Path(str(raw)).expanduser()
        candidates.extend((raw_path, root / raw_path))
    if basename:
        candidates.extend((root / map_name / "traj/annotations/images" / basename,
                           root / basename,
                           Path("/DATA/DATANAS1/UE_EXE/maps") / map_name / "traj/annotations/images" / basename))
    for path in candidates:
        if path.is_file():
            return path.resolve()
    return None


def _image_payload(value: Any, *, max_side: int = 768) -> dict[str, str]:
    if isinstance(value, np.ndarray):
        image = Image.fromarray(value.astype(np.uint8)).convert("RGB")
    elif isinstance(value, Image.Image):
        image = value.convert("RGB")
    elif isinstance(value, (bytes, bytearray)):
        image = Image.open(io.BytesIO(value)).convert("RGB")
    else:
        image = Image.open(value).convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=82, optimize=True)
    return {"encoding": "base64", "mime_type": "image/jpeg",
            "data": base64.b64encode(buffer.getvalue()).decode("ascii")}


def _depth_min(depth: Any, *, minimum_valid: int = 64) -> float | None:
    if depth is None:
        return None
    array = np.asarray(depth, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2:
        return None
    h, w = array.shape
    band = array[int(0.15*h):int(0.85*h), int(0.25*w):int(0.75*w)]
    valid = band[np.isfinite(band) & (band > 0.05) & (band < 100.0)]
    if valid.size < minimum_valid:
        return None
    return float(np.percentile(valid, 5))


def _depth_colormap(depth: Any, *, near_m: float = 0.2,
                    far_m: float = 20.0) -> np.ndarray | None:
    """Render metric depth as a legible blue-to-red RGB image."""
    if depth is None:
        return None
    array = np.asarray(depth, dtype=np.float32)
    if array.ndim == 3:
        array = array[..., 0]
    if array.ndim != 2:
        return None
    valid = np.isfinite(array) & (array >= near_m) & (array <= far_m)
    scaled = np.clip((array - near_m) / (far_m - near_m), 0.0, 1.0)
    stops = np.array([0.0, 0.25, 0.5, 0.75, 1.0], dtype=np.float32)
    colors = np.array([[35, 35, 180], [0, 190, 255], [30, 210, 80],
                       [255, 220, 0], [220, 30, 20]], dtype=np.float32)
    rgb = np.stack([np.interp(scaled, stops, colors[:, channel])
                    for channel in range(3)], axis=-1)
    rgb[~valid] = (0, 0, 0)
    return np.rint(rgb).astype(np.uint8)


def _parse_decision(raw: str) -> dict[str, Any]:
    text = raw.strip()
    if text.startswith("```"):
        text = text.removeprefix("```json").removeprefix("```").removesuffix("```").strip()
    try:
        result = json.loads(text)
    except ValueError:
        start = text.find("{")
        if start < 0:
            raise ValueError("VLM response contains no JSON object")
        result, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(result, dict):
        raise ValueError("VLM response must be a JSON object")
    action_value = result.get("action", result.get("next_action", result.get("decision")))
    if action_value is None and isinstance(result.get("actions"), list) and result["actions"]:
        action_value = result["actions"][0]
    if isinstance(action_value, Mapping):
        action_value = next((action_value[key] for key in ("action", "name", "type")
                             if key in action_value), None)
    if action_value is None:
        action_value = next((result[key] for key in ("action_type", "move", "command")
                             if key in result), None)
    action = str(action_value or "").strip().lower().replace(" ", "_")
    action = ACTION_ALIASES.get(action, action)
    if action not in ALLOWED_ACTIONS:
        raise ValueError(f"VLM returned unsupported action {action[:80]!r}; keys={sorted(result)[:20]}")
    return {"action": action,
            "step_m": float(result.get("step_m", 1.0)),
            "turn_degrees": float(result.get("turn_degrees", 45.0)),
            "reason": str(result.get("reason", ""))[:500],
            "target_visible": result.get("target_visible", "uncertain")}


def _request_action(client: OpenAICompatibleClient, task: Mapping[str, Any],
                    target_image: Path | None, raw: Mapping[str, Any],
                    history: list[dict[str, Any]], *, camera_count: int = 1,
                    image_max_side: int = 384) -> dict[str, Any]:
    rgb = raw.get("rgb") or []
    if not rgb:
        raise RuntimeError("simulator observation has no camera RGB")
    camera_names = ["front", "left", "right", "down"]
    images: dict[str, Any] = {}
    camera_count = max(1, min(4, int(camera_count)))
    for index, frame in enumerate(rgb[:camera_count]):
        label = camera_names[index] if index < len(camera_names) else f"camera_{index}"
        images[f"camera_{label}"] = _image_payload(frame, max_side=image_max_side)
    depth = raw.get("depth") or []
    for index, frame in enumerate(depth[:camera_count]):
        label = camera_names[index] if index < len(camera_names) else f"camera_{index}"
        rendered = _depth_colormap(frame)
        if rendered is not None:
            images[f"depth_{label}_pseudo_color"] = _image_payload(rendered, max_side=image_max_side)
    if target_image:
        images["target_reference"] = _image_payload(target_image, max_side=image_max_side)
    description = str(task.get("description") or task.get("Landmark") or task.get("category") or "the target")
    category = str(task.get("category") or task.get("goal_true_name") or "")
    prompt = {
        "kind": "uav_direct_visual_navigation",
        "task": f"Find and approach the {category or 'described target'}: {description}",
        "camera_order": camera_names[:camera_count],
        "allowed_actions": sorted(ALLOWED_ACTIONS),
        "depth_visualization": "Blue is near (0.2 m), red is far (20 m), black is invalid/out of range.",
        "action_limits": {"translation_m": [0.25, 1.0], "turn_degrees": [15, 90]},
        "previous_actions": history[-8:],
        "instruction": (
            "Look at the task description, current RGB images, and aligned metric-depth pseudo-color images. "
            "Choose ONE next action. "
            "Prefer moving toward the target when its direction is clear; use turns to inspect when uncertain. "
            "Do not rotate repeatedly without trying useful translation when a clear route is visible. "
            "Use stop only when the target is clearly visible at close range. "
            "Do not infer unseen map structure or coordinates."
        ),
        "required_json": {"action": "exactly one of forward|left|right|rotl|rotr|stop",
                          "step_m": "0.25 to 1.0 for translation",
                          "turn_degrees": "15 to 90 for rotation", "target_visible": "yes|no|uncertain",
                          "reason": "short visual rationale"},
        **images,
    }
    return _parse_decision(client(prompt))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", type=Path, default=Path("/DATA/DATANAS1/AerialDojo/SemanticOGS/ID_TESTS/1_BaseTasks/N_Island_0_B_Test/Task.json"))
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--model-config", type=Path, default=ROOT / "configs/model.local.json")
    parser.add_argument("--server-port", type=int, default=35004)
    parser.add_argument("--gpu-id", type=int, default=4)
    parser.add_argument("--sim-connect-timeout", type=int, default=120)
    parser.add_argument("--max-actions", type=int, default=100)
    parser.add_argument("--target-image-root", type=Path,
                        default=Path.home() / "graphwm_assets" / "target_crops")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "experiments/llm_direct_visual")
    parser.add_argument("--forward-clearance-reserve", type=float, default=1.0)
    parser.add_argument("--disable-depth-gate", action="store_true",
                        help="ablation: execute bounded translations without local depth clearance rejection")
    parser.add_argument("--max-llm-errors", type=int, default=3)
    parser.add_argument("--camera-count", type=int, default=1,
                        help="number of aligned RGB/depth cameras sent to the VLM")
    parser.add_argument("--image-max-side", type=int, default=384,
                        help="maximum side length for each image sent to the VLM")
    parser.add_argument("--llm-timeout-s", type=float, default=120.0,
                        help="per-request timeout for the multimodal model")
    parser.add_argument("--llm-retries", type=int, default=1,
                        help="maximum transport retries for each model request")
    args = parser.parse_args()

    if (args.max_actions <= 0 or not 0.0 <= args.forward_clearance_reserve <= 10.0
            or args.llm_timeout_s <= 0 or args.llm_retries < 0 or args.max_llm_errors <= 0):
        parser.error("invalid action budget, camera count, image size, or clearance reserve")
    if not 1 <= args.camera_count <= 4 or args.image_max_side < 128:
        parser.error("camera-count must be 1..4 and image-max-side must be >=128")
    task_rows = load_task_file(args.task_file)
    matches = [x for x in task_rows if str(x.get("episode_id", x.get("task_id", ""))) == args.task_id]
    if len(matches) != 1:
        parser.error(f"expected exactly one task with id {args.task_id}")
    task = matches[0]
    target_image = _resolve_target_image(task, args.target_image_root)
    model_config = replace(ModelClientConfig.from_json(args.model_config),
                           timeout_s=args.llm_timeout_s, max_retries=args.llm_retries)
    client = OpenAICompatibleClient(model_config)
    aerialdojo_source = Path(os.environ.get("CGPSN_AERIALDOJO_SOURCE", "/DATA/DATANAS1/AerialDojo/AerialDojo"))
    scene_config = Path(os.environ.get(
        "CGPSN_SCENE_CONFIG", str(aerialdojo_source / "config/sim_config/scene_collision.jsonc")
    )).expanduser()
    if not scene_config.is_file():
        parser.error(f"scene config is missing: {scene_config}")
    provenance = {
        "controller_source_sha256": hashlib.sha256(
            (_sha256_file(Path(__file__)) + _sha256_file(ROOT / "src/psn_uav/model_client.py")).encode("ascii")
        ).hexdigest(),
        "scene_config_path": str(scene_config.resolve()),
        "scene_config_sha256": _sha256_file(scene_config),
    }

    sys.path.insert(0, str(aerialdojo_source))
    from AerialDojo.env_uav import SimpleUAVEnv, UAVEnvConfig
    config = UAVEnvConfig(server_host="127.0.0.1", server_port=args.server_port,
                          gpu_id=args.gpu_id, connect_timeout=args.sim_connect_timeout,
                          batch_size=1, max_steps=args.max_actions, success_distance=3.0,
                          cameras=("0", "1", "2", "3"), motion_mode="teleport",
                          rgb_mode="png", depth_mode="float32_m", terminate_on_success=True,
                          scene_config_name="scene_collision.jsonc", teleport_settle_seconds=0.15)
    env = SimpleUAVEnv(tasks=[task], config=config)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"episode_{args.task_id}.json"
    actions: list[dict[str, Any]] = []
    errors = 0
    started = time.monotonic()
    try:
        raw = env.reset(batch=[task])[0]
        history: list[dict[str, Any]] = []
        while len(actions) < args.max_actions and not bool(raw.get("done")):
            before_pose = raw.get("pose")
            try:
                decision = _request_action(client, task, target_image, raw, history,
                                           camera_count=args.camera_count,
                                           image_max_side=args.image_max_side)
                errors = 0
            except Exception as exc:
                errors += 1
                decision = {"action": "rotr", "step_m": 45.0, "turn_degrees": 45.0,
                            "target_visible": "uncertain",
                            "reason": f"llm_error:{type(exc).__name__}:{str(exc)[:300]}"}
                if errors >= args.max_llm_errors:
                    decision["action"] = "stop"
            action = str(decision["action"])
            is_translation = action in {"forward", "left", "right"}
            step_m = min(1.0, max(0.25, float(decision.get("step_m", 1.0)))) if is_translation else None
            step_size = min(90.0, max(15.0, float(decision.get("turn_degrees", 45.0)))) if action in {"rotl", "rotr"} else step_m
            depth_values = raw.get("depth") or []
            camera_for_action = {"forward": 0, "left": 1, "right": 2}.get(action)
            clearance = (_depth_min(depth_values[camera_for_action])
                         if camera_for_action is not None and len(depth_values) > camera_for_action
                         else None)
            blocked_reason = None
            if not args.disable_depth_gate and action in {"forward", "left", "right"} and (
                clearance is None or clearance < step_m + args.forward_clearance_reserve
            ):
                blocked_reason = f"{action}_depth_unknown_or_insufficient"
            if blocked_reason:
                action = "rotr"
                step_size = 45.0
            next_raw, _, dones, infos = env.step([action], step_sizes=[step_size], is_fixed=False)
            raw = next_raw[0]
            info = {**raw, **(infos[0] if infos else {})}
            if dones:
                info["done"] = bool(dones[0])
            row = {"index": len(actions), "decision": decision, "executed_action": action,
                   "step_size": step_size, "forward_clearance_m": clearance,
                   "blocked_reason": blocked_reason, "pose_before": before_pose,
                   "pose_after": raw.get("pose"), "collision": bool(info.get("collision")),
                   "task_success": bool(info.get("success")),
                   "distance_to_goal": info.get("distance_to_goal"),
                   "llm_diagnostics": dict(client.last_diagnostics),
                   "target_image": str(target_image)}
            actions.append(row)
            checkpoint = {
                "task_id": args.task_id,
                "policy": "direct_visual_llm_no_conceptgraph",
                "model": model_config.model,
                "status": "running",
                "task_success": bool(raw.get("success")),
                "oracle_success": bool(raw.get("oracle_success")),
                "collision": bool(raw.get("collision")),
                "termination_reason": raw.get("termination_reason"),
                "action_count": len(actions),
                "final_distance_to_goal": raw.get("distance_to_goal"),
                "path_length_m": raw.get("move_distance"),
                "elapsed_s": round(time.monotonic() - started, 2),
                "actions": actions,
                "run_configuration": {"server_port": args.server_port, "gpu_id": args.gpu_id,
                                      "max_actions": args.max_actions,
                                      "depth_pseudo_color": True,
                                      "local_depth_gate_enabled": not args.disable_depth_gate,
                                      "llm_timeout_s": args.llm_timeout_s,
                                      "llm_retries": args.llm_retries,
                                      "camera_count": args.camera_count,
                                      "image_max_side": args.image_max_side,
                                      "target_image": str(target_image) if target_image else None,
                                      **provenance},
            }
            output.write_text(json.dumps(checkpoint, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
            history.append({"action": action, "reason": decision.get("reason"),
                            "target_visible": decision.get("target_visible"),
                            "distance_change_m": None})
            if len(history) > 1:
                try:
                    before = float(actions[-2].get("distance_to_goal"))
                    after = float(row.get("distance_to_goal"))
                    history[-1]["distance_change_m"] = round(after-before, 3)
                except (TypeError, ValueError):
                    pass
        result = {"task_id": args.task_id, "policy": "direct_visual_llm_no_conceptgraph",
                  "model": model_config.model, "task_success": bool(raw.get("success")),
                  "oracle_success": bool(raw.get("oracle_success")),
                  "collision": bool(raw.get("collision")), "termination_reason": raw.get("termination_reason"),
                  "action_count": len(actions), "final_distance_to_goal": raw.get("distance_to_goal"),
                  "path_length_m": raw.get("move_distance"), "elapsed_s": round(time.monotonic()-started, 2),
                  "actions": actions,
                  "run_configuration": {"server_port": args.server_port, "gpu_id": args.gpu_id,
                                        "max_actions": args.max_actions,
                                        "depth_pseudo_color": True,
                                        "local_depth_gate_enabled": not args.disable_depth_gate,
                                        "llm_timeout_s": args.llm_timeout_s,
                                        "llm_retries": args.llm_retries,
                                        "camera_count": args.camera_count,
                                        "image_max_side": args.image_max_side,
                                        "forward_clearance_reserve": args.forward_clearance_reserve,
                                        "target_image": str(target_image) if target_image else None,
                                        **provenance}}
        output.write_text(json.dumps(result, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
        print(json.dumps({k:v for k,v in result.items() if k != "actions"}, ensure_ascii=False, indent=2))
        return 0
    finally:
        env.close()


if __name__ == "__main__":
    raise SystemExit(main())
