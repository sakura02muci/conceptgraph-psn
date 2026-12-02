"""Executable starting point for skill and planner-prompt evolution."""

import base64
import hashlib
import json
import math

from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap
from conceptgraphs_uav.graph import ConceptGraphBuilder
from psn_uav.model_client import OpenAICompatibleClient, multimodal_content
from .active_navigation import motion_evidence
from .first_step_navigation import _first_steps
from .llm_grounding import CAMERAS, LLMVisualGrounder
from .motion import yaw_from_quaternion_xyzw
from .planner import JsonLLMPlanner
from .seed_prompts import PROMPTS
from .sim_routes import _integrate_local_space


SKILLS = {
    "explore_region": "Execute one listed body-relative movement or turn. id is a direction ID.",
    "confirm_target": "Compare one current candidate crop with the reference image. id is a candidate ID.",
    "stop": "Issue Stop and end the episode. id is null.",
}


class SeedClient(OpenAICompatibleClient):
    def __init__(self, config, audit_dir, **kwargs):
        super().__init__(config, **kwargs)
        self.audit_dir = audit_dir
        self.image_dir = audit_dir / "images"
        self.image_dir.mkdir(parents=True)

    def _messages(self, payload):
        # The transport receives only this role's instructions and the observation.
        data = {k: v for k, v in payload.items() if k not in ("kind", "policy")}
        parts = multimodal_content(data)
        archived = []
        for part in parts:
            if part["type"] != "image_url":
                archived.append(part)
                continue
            encoded = part["image_url"]["url"].split(",", 1)[1]
            jpeg = base64.b64decode(encoded)
            filename = hashlib.sha256(jpeg).hexdigest() + ".jpg"
            path = self.image_dir / filename
            if not path.is_file():
                path.write_bytes(jpeg)
            archived.append({"type": "image_file", "path": "images/" + filename})
        system = {"role": "system", "content": PROMPTS[payload["kind"]]}
        with (self.audit_dir / "requests.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"role_type": payload["kind"],
                                     "messages": [system, {"role": "user", "content": archived}]},
                                    ensure_ascii=False) + "\n")
        return [system, {"role": "user", "content": parts}]

    def __call__(self, payload):
        reply = super().__call__(payload)
        with (self.audit_dir / "responses.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"role_type": payload["kind"], "response": reply}, ensure_ascii=False) + "\n")
        return reply


def direction_options(raw, pose, local_space):
    state = raw["state"]
    yaw = yaw_from_quaternion_xyzw(state.get("orientation", state.get("quaternionr")))
    checks = _first_steps(local_space, pose, yaw, raw, .65, .45, 1.25, True, max_step_m=1.)
    options = {c["action"]: c["step_m"] for c in checks if c["step_m"] > 0}
    down = motion_evidence(raw, "descend", vertical_reserve_m=1.75)
    if down["step_m"] and down["measured_fraction"] >= .6:
        options["descend"] = min(.5, down["step_m"])
    options.update(rotl=15., rotr=15.)
    return options


def parse_object(reply):
    try:
        obj = json.loads(reply)
    except (ValueError, TypeError):
        return {}
    return obj if isinstance(obj, dict) else {}


def run_episode(env, client, task, task_text, label, reference, *, max_actions, max_decisions):
    builder = ConceptGraphBuilder(fov_degrees=90., point_stride=8, association_threshold=.73)
    builder.scene_graph.evidence_aware = True
    grounder = LLMVisualGrounder(client, builder, task_text, label)
    space = LocalFreeSpaceMap(resolution_m=.5, max_range_m=15., body_radius_m=.65, body_half_height_m=.45)
    raw = env.reset(batch=[task])[0]
    if raw.get("done") or raw.get("collision"):
        raise RuntimeError("expected a nonterminal reset")
    trace, decisions = [], []
    info = raw
    initial_distance = float(raw["distance_to_goal"])
    minimum = initial_distance
    last_result = None
    observed_at = -1
    reason = "decision_budget"
    for _ in range(max_decisions):
        step = len(trace)
        if step != observed_at:
            pose = list(map(float, raw["state"]["position"]))
            current = {"pose": pose, "raw": raw, "candidate_evidence": {}, "target_image_reference": reference}
            _integrate_local_space(space, current)
            grounder.refresh(current, step)
            moves = direction_options(raw, pose, space)
            candidates = current["candidate_evidence"]
            images = {}
            for name, rgb, depth in zip(CAMERAS[:4], raw["rgb"], raw["depth"]):
                images[name] = {"rgb": JsonLLMPlanner._image_payload(rgb),
                                "depth": JsonLLMPlanner._image_payload(depth, depth=True)}
            if set(images) != set(CAMERAS[:4]) or any(None in view.values() for view in images.values()):
                raise RuntimeError("expected four decodable RGB-D views")
            observed_at = step
        graph = builder.scene_graph.to_dict()
        options = {"directions": moves, "current_candidates": {
            key: {"camera": c["camera_id"], "box_xyxy_pixels": c["bbox_xyxy"],
                  "estimated_distance_m": round(math.dist(pose, c["measured_center"]), 3)}
            for key, c in candidates.items()}}
        state = raw["state"]
        observation = {"pose_m": pose, "yaw_rad": yaw_from_quaternion_xyzw(
            state.get("orientation", state.get("quaternionr"))),
            "observed_nodes": [{k: n[k] for k in ("node_id", "label", "centroid")} for n in graph["nodes"]],
            **options, "last_result": last_result, "action_count": step}
        reply = client({"kind": "plan", "task": task_text, "reference": reference, "skills": SKILLS,
                        "views": images, "direction_units": "metres for translations, degrees for turns",
                        "depth_colours": "blue 0.2 m to red 20 m, black invalid", **observation})
        parsed = parse_object(reply)
        skill, selected = parsed.get("skill"), parsed.get("id")
        record = {"action_count_before": step, "observation": observation, "response": reply}
        decisions.append(record)
        if set(parsed) != {"skill", "id"}:
            valid = False
        elif skill == "stop":
            valid = selected is None
        else:
            valid = isinstance(selected, str) and (
                (skill == "explore_region" and selected in moves) or
                (skill == "confirm_target" and selected in candidates))
        if not valid:
            last_result = {"status": "invalid_call"}
        elif skill == "confirm_target":
            crop = candidates[selected]
            response = client({"kind": "verify", "task": task_text, "reference": reference,
                               "candidate_crop": crop["image"]})
            verdict = parse_object(response).get("verdict")
            if verdict not in ("match", "mismatch", "uncertain"):
                verdict = "invalid_verdict"
            record["verification_response"] = response
            last_result = {"skill": skill, "id": selected, "verdict": verdict}
        else:
            action = "stop" if skill == "stop" else selected
            size = moves.get(action)
            batch, _, dones, infos = env.step([action], step_sizes=[size], is_fixed=False)
            raw = batch[0]
            info = {**raw, **infos[0]}
            distance = float(info["distance_to_goal"])
            minimum = min(minimum, distance)
            trace.append({"index": step + 1, "action": action, "step_size": size,
                          "pose_before": pose, "pose_after": list(map(float, raw["state"]["position"])),
                          "distance_to_goal": distance, "collision": bool(info.get("collision"))})
            last_result = {"skill": skill, "id": selected, "status": "executed"}
            if info.get("collision") or dones[0] or action == "stop" or step + 1 == max_actions:
                if info.get("collision"):
                    reason = "collision"
                else:
                    reason = info.get("termination_reason") or ("stop" if action == "stop" else "max_steps")
                record["result"] = last_result
                break
        record["result"] = last_result

    collision = any(entry["collision"] for entry in trace)
    final = float(info["distance_to_goal"])
    success = bool(trace and trace[-1]["action"] == "stop" and final <= 3. and not collision)
    return {"policy": "evolution_seed", "task_id": str(task.get("episode_id", task.get("task_id"))),
            "prompts": PROMPTS, "skills": SKILLS, "initial_distance_m": initial_distance,
            "action_count": len(trace), "decision_budget": max_decisions, "action_budget": max_actions,
            "decisions": decisions, "action_trace": trace, "llm_grounding_audit": grounder.audit,
            "evaluation": {"task_success": success, "oracle_success_ever": minimum <= 3., "collision": collision},
            "simulator_feedback": {"success": success, "oracle_success": minimum <= 3., "collision": collision,
                                   "distance_to_goal": final, "move_distance": info.get("move_distance"),
                                   "termination_reason": reason}}
