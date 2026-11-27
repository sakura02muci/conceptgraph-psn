"""Ground an LLM's current-view target box using the simulator's metric depth."""

from __future__ import annotations

import json
import math
import re

import numpy as np

from conceptgraphs_uav.frame import UAVFrame, _decode_rgb
from conceptgraphs_uav.geometry import DEPTH_INVALID_SATURATION_M

from .planner import JsonLLMPlanner
from .sim_perception import _camera_extrinsics


CAMERAS = ("front", "left", "right", "down", "up")
HORIZONTAL_CAMERAS = CAMERAS[:3]
DOWN_RECHECK_INTERVAL = 4
LOW_TARGET = re.compile(r"\b(box(?:es)?|cartons?|ground[- ]level|floor[- ]level|on the (?:floor|ground))\b", re.I)


def _pixel_box(box, width, height):
    if not isinstance(box, list) or len(box) != 4 or any(
            type(value) not in (int, float) or not 0 <= value <= 1000 for value in box):
        return None
    x1, y1, x2, y2 = [round(v * size / 1000) for v, size in zip(box, (width, height, width, height))]
    return (x1, y1, x2, y2) if x2 - x1 >= 8 and y2 - y1 >= 8 else None


def _depth_support(depth, box):
    x1, y1, x2, y2 = box
    dx, dy = (x2 - x1) // 4, (y2 - y1) // 4
    inner = depth[y1 + dy:y2 - dy, x1 + dx:x2 - dx]
    valid = np.isfinite(inner) & (inner > .1) & (inner < DEPTH_INVALID_SATURATION_M)
    if np.count_nonzero(valid) < max(8, .5 * inner.size):
        return None
    z = float(np.median(inner[valid]))
    keep = valid & (np.abs(inner - z) <= max(.25, .10 * z))
    if np.count_nonzero(keep) < max(8, .6 * np.count_nonzero(valid)):
        return None
    mask = np.zeros(depth.shape, dtype=bool)
    mask[y1 + dy:y2 - dy, x1 + dx:x2 - dx] = keep
    return mask


class LLMVisualGrounder:
    def __init__(self, request, builder, task, label, capture=None, *, adaptive_down=False):
        self.request, self.builder, self.task, self.label = request, builder, task, label
        self.capture = capture
        self.audit = []
        self.adaptive_down = adaptive_down
        self.low_target = bool(LOW_TARGET.search(f"{label} {task}"))
        self.last_down = -DOWN_RECHECK_INTERVAL

    def refresh(self, observation, action_count):
        """Ground once per live observation, with an optional second request for down."""
        if observation.get("llm_grounded"):
            return
        raw = observation["raw"]
        rgbs = raw.get("rgb") or []
        views = {}
        for index, rgb in enumerate(rgbs[:len(CAMERAS)]):
            encoded = JsonLLMPlanner._image_payload(rgb)
            if encoded is not None:
                views[CAMERAS[index]] = encoded
        observation["llm_grounded"] = True
        prior = self.audit[-1] if self.audit else {}
        first = {k: v for k, v in views.items() if not self.adaptive_down or k in HORIZONTAL_CAMERAS}
        if self.adaptive_down and not first and "down" in views:
            first = {"down": views["down"]}
        audit = self._audit(action_count, first)
        self.audit.append(audit)
        self._ground(observation, first, audit)
        if not self.adaptive_down:
            return
        requests = [dict(audit)] if first else []
        if "down" in first:
            self.last_down = action_count
        down_reason = None
        if "down" in views and "down" not in first and audit["status"] != "grounded":
            if prior.get("status") == "grounded":
                down_reason = "candidate_lost"
            elif self.low_target:
                down_reason = "low_target"
            elif action_count - self.last_down >= DOWN_RECHECK_INTERVAL:
                down_reason = "periodic_no_grounded_candidate"
        if down_reason:
            self.last_down = action_count
            retry = self._audit(action_count, {**first, "down": views["down"]})
            old_crop = observation.pop("llm_visual_crop", None)
            self._ground(observation, {**first, "down": views["down"]}, retry, fallback=True)
            requests.append({**retry, "trigger": down_reason})
            if retry["status"] == "grounded" or old_crop is None:
                audit.clear()
                audit.update(retry)
            else:
                observation["llm_visual_crop"] = old_crop
        audit["camera_requests"] = requests

    @staticmethod
    def _audit(action_count, views):
        return {"action_count": action_count, "status": "no_image", "request_made": bool(views),
                "camera_views_sent": list(views)}

    def _ground(self, observation, views, audit, *, fallback=False):
        if not views:
            return
        raw = observation["raw"]
        rgbs, depths = raw.get("rgb") or [], raw.get("depth") or []
        action_count = audit["action_count"]
        payload = {
            "kind": "llm_visual_grounding",
            "policy": (
                "Find the specified instance in the current camera views. The reference is only an "
                "appearance example, never a current view or a location. Prefer unique parts, markings "
                "and surroundings over a shared category; when several objects fit equally or evidence "
                "is too weak, return {\"target\":null}. Otherwise return JSON only: "
                '{"target":{"camera":"left","box_xyxy":[x1,y1,x2,y2],"reason":"visible evidence"}}. '
                "Use the exact current camera name and a tight box around the visible object. Each "
                "coordinate is normalized to 0..1000 across that image, measured from top left. "
                "Never use the reference image as the camera or invent coordinates."
            ),
            "task": self.task,
            "current_views": views,
            "target_reference_image": observation.get("target_image_reference"),
        }
        if self.capture is not None:
            self.capture(payload, action_count, fallback=True) if fallback else self.capture(payload, action_count)
        response = self.request(payload)
        try:
            result = json.loads(response)
        except (TypeError, ValueError):
            audit["status"] = "invalid_response"
            return
        if not isinstance(result, dict) or "target" not in result:
            audit["status"] = "invalid_response"
            return
        target = result["target"]
        if target is None:
            audit["status"] = "no_target"
            return
        if not isinstance(target, dict) or not isinstance(target.get("camera"), str) or target["camera"] not in views:
            audit["status"] = "invalid_camera"
            return
        name = target["camera"]
        index = CAMERAS.index(name)
        audit.update(camera=name, reason=str(target.get("reason", ""))[:300])
        rgb = _decode_rgb(rgbs[index])
        box = _pixel_box(target.get("box_xyxy"), rgb.shape[1], rgb.shape[0])
        if box is None:
            audit["status"] = "invalid_box"
            return
        audit["bbox_xyxy"] = list(box)
        x1, y1, x2, y2 = box
        pad = max(x2 - x1, y2 - y1) // 2
        crop = {
            "image": JsonLLMPlanner._image_payload(rgb[y1:y2, x1:x2]),
            "context_image": JsonLLMPlanner._image_payload(
                rgb[max(0, y1-pad):y2+pad, max(0, x1-pad):x2+pad]),
            "camera_id": name, "bbox_xyxy": list(box), "step": action_count,
            "source": "llm_visual_grounding",
        }
        observation["llm_visual_crop"] = crop
        depth = np.asarray(depths[index], dtype=np.float32) if index < len(depths) else np.empty((0, 0))
        if depth.ndim == 3:
            depth = depth[..., 0]
        # RGB and metric depth must cover the same field of view in this rig.
        # Use normalized coordinates to account for different raster sizes.
        depth_box = _pixel_box(target["box_xyxy"], depth.shape[1], depth.shape[0]) if depth.ndim == 2 else None
        mask = _depth_support(depth, depth_box) if depth_box else None
        if mask is None:
            audit["status"] = "insufficient_target_depth"
            return
        state = raw.get("state") or raw.get("sensors", {}).get("state", {})
        quaternion = np.asarray(state.get("orientation", state.get("quaternionr", [])), dtype=np.float32)
        if quaternion.shape != (4,) or not np.isfinite(quaternion).all() or not np.linalg.norm(quaternion):
            audit["status"] = "invalid_pose"
            return
        rotation, translation = _camera_extrinsics(index, raw)
        frame = UAVFrame(rgb, depth, np.asarray(observation["pose"], dtype=np.float32), quaternion,
                         action_count, {"camera_id": str(index), "cam_R": rotation.tolist(),
                                        "cam_t": translation.tolist(), "detector": "llm_visual_grounding",
                                        "geometry_source": "llm_box_depth_support"})
        node_id = self.builder.add_detection(
            frame, {"bbox_xyxy": depth_box, "label": self.label, "confidence": .8},
            caption=audit["reason"], mask=mask,
        )
        if not node_id:
            audit["status"] = "target_projection_failed"
            return
        node = self.builder.scene_graph.graph.nodes[node_id]
        center = list(node["centroid_history"][-1])
        crop.update(measured_center=center, node_id=node_id)
        observation["candidate_evidence"][node_id] = crop
        observation["graph"] = self.builder.finalize(near_distance=30.).to_dict()
        audit.update(status="grounded", node_id=node_id, measured_center=center)


def corroborates_stop(previous_hits, pose, center, *, min_baseline=.5, max_center_delta=.75):
    """Require translation and angular parallax, plus consistent RGB-D locations."""
    ray = np.asarray(pose) - center
    for old_pose, old_center in previous_hits:
        if math.dist(old_pose, pose) < min_baseline or math.dist(old_center, center) > max_center_delta:
            continue
        old_ray = np.asarray(old_pose) - center
        product = float(np.linalg.norm(ray) * np.linalg.norm(old_ray))
        if product > 1e-6 and float(ray @ old_ray) <= product * math.cos(math.radians(15.)):
            return True
    return False
