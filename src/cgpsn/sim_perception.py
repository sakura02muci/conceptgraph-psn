"""Ground RGB-D detections and reference crops in the simulator scene graph."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np
import torch
from PIL import Image

from .camera_rig import camera_offsets_body
from .planner import JsonLLMPlanner
from conceptgraphs_uav.frame import UAVFrame, _decode_rgb
from conceptgraphs_uav.graph import ConceptGraphBuilder
if TYPE_CHECKING:
    from conceptgraphs_uav.groundingdino_detector import GroundingDINODetector


def _resolve_target_image(task: Mapping[str, Any], root: Path) -> Path | None:
    """Resolve a public target crop without exposing evaluator coordinates."""
    raw = task.get("target_image") or task.get("goal_image")
    map_name = str(task.get("map_name") or "")
    object_name = str(task.get("goal_object_name") or task.get("object_name") or "")
    basename = Path(str(raw)).name if raw else ""
    # The active benchmark task file uses Unreal actor names, while the public
    # crop manifest maps episode IDs to annotation object IDs. Resolve that
    # manifest before falling back to the actor-name convention.
    if not basename:
        episode_id = str(task.get("episode_id", task.get("task_id", "")))
        manifest_paths = (
            root.parent / "runtime" / "AerialDojo" / "example"
            / "TASKS" / "SemanticOGS" / "Seen" / "BaseTasks" / "Testset"
            / f"{map_name}_target_images.json",
            Path(os.environ.get("CGPSN_AERIALDOJO_SOURCE", "/DATA/DATANAS1/AerialDojo/AerialDojo"))
            / "example" / "TASKS" / "SemanticOGS" / "Seen" / "BaseTasks" / "Testset"
            / f"{map_name}_target_images.json",
        )
        for manifest_path in manifest_paths:
            try:
                if not manifest_path.is_file():
                    continue
                records = json.loads(manifest_path.read_text(encoding="utf-8"))
                match = next((item for item in records
                              if str(item.get("episode_id", item.get("task_id", ""))) == episode_id), None)
                if match and match.get("target_image"):
                    basename = Path(str(match["target_image"])).name
                    break
            except (OSError, TypeError, ValueError):
                continue
    if not basename and object_name:
        stem = object_name if object_name.startswith("object_") else f"object_{object_name}"
        basename = f"{stem}.png"
    if not basename:
        return None
    raw_path = Path(str(raw)).expanduser() if raw else None
    candidates = []
    if raw_path is not None:
        candidates.extend((raw_path, root / raw_path))
    candidates.extend((
        root / map_name / "traj" / "annotations" / "images" / basename,
        root / map_name / basename,
        root / basename,
        Path("/DATA/DATANAS1/UE_EXE/maps") / map_name / "traj" / "annotations" / "images" / basename,
    ))
    for candidate in candidates:
        try:
            if candidate.is_file():
                return candidate.resolve()
        except OSError:
            continue
    return None


class VisualCropEncoder:
    """Local crop embeddings independent of a target query image."""

    def __init__(self, device: str, model_root: Path):
        import clip
        self.device = device
        checkpoint = model_root / "ViT-B-32.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError("Evidence-aware navigation requires the local CLIP checkpoint")
        self.model, self.preprocess = clip.load(str(checkpoint), device=device)
        self.model.eval()

    def encode_boxes(self, image, boxes):
        crops = [TargetImageMatcher._crop(image, list(box)) for box in boxes]
        indices = [i for i, crop in enumerate(crops) if crop is not None]
        result = [None] * len(boxes)
        if indices:
            batch = torch.stack([self.preprocess(Image.fromarray(crops[i].astype(np.uint8))) for i in indices]).to(self.device)
            with torch.no_grad():
                values = self.model.encode_image(batch).float()
                values = values / values.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            for i, value in zip(indices, values.cpu().numpy()):
                result[i] = value
        return result


class TargetImageMatcher:
    """Optional CLIP image-to-crop matcher used to curate target detections.

    GroundingDINO still proposes boxes and supplies the scene vocabulary. CLIP
    only ranks those boxes against the public target crop; it never invents a
    world position or bypasses the depth projection.
    """

    def __init__(self, reference_path: Path, device: str, model_root: Path):
        import clip

        self.reference_path = reference_path
        self.device = device
        checkpoint = model_root / "ViT-B-32.pt"
        model_spec = str(checkpoint) if checkpoint.is_file() else "ViT-B/32"
        self.model, self.preprocess = clip.load(
            model_spec, device=device, download_root=str(model_root)
        )
        self.model.eval()
        reference = Image.open(reference_path).convert("RGB")
        width, height = reference.size
        crop = reference.crop((int(0.10 * width), int(0.10 * height),
                               max(2, int(0.90 * width)), max(2, int(0.90 * height))))
        batch = torch.stack([self.preprocess(reference), self.preprocess(crop)]).to(device)
        with torch.no_grad():
            features = self.model.encode_image(batch).float()
        self.references = features / features.norm(dim=-1, keepdim=True).clamp_min(1e-8)

    @staticmethod
    def _crop(image: np.ndarray, box: list[float]) -> np.ndarray | None:
        height, width = image.shape[:2]
        x1, y1, x2, y2 = [int(round(float(value))) for value in box]
        x1, x2 = max(0, min(width - 1, x1)), max(0, min(width, x2))
        y1, y2 = max(0, min(height - 1, y1)), max(0, min(height, y2))
        if x2 - x1 < 12 or y2 - y1 < 12:
            return None
        return image[y1:y2, x1:x2]

    def encode_crop(self, image: np.ndarray, box: list[float]) -> np.ndarray | None:
        crop = self._crop(image, box)
        if crop is None:
            return None
        with torch.no_grad():
            feature = self.model.encode_image(
                self.preprocess(Image.fromarray(crop.astype(np.uint8)).convert("RGB"))
                .unsqueeze(0).to(self.device)
            ).float()[0]
        feature = feature / feature.norm().clamp_min(1e-8)
        return feature.detach().cpu().numpy().astype(np.float32)

    def score(self, embedding: np.ndarray | None) -> float:
        if embedding is None:
            return 0.0
        value = torch.as_tensor(embedding, dtype=torch.float32, device=self.references.device)
        value = value / value.norm().clamp_min(1e-8)
        scores = self.references @ value
        return float(0.65 * scores.max().item() + 0.35 * scores.mean().item())


def _camera_extrinsics(camera_index: int, raw=None) -> tuple[np.ndarray, np.ndarray]:
    """Return body-frame RGB-D camera extrinsics from collision.jsonc."""
    angle = math.radians({1: -90.0, 2: 90.0}.get(int(camera_index), 0.0))
    c, s = math.cos(angle), math.sin(angle)
    if camera_index in (1, 2):
        rotation = np.asarray([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    elif camera_index == 3:
        rotation = np.asarray([[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float32)
    elif camera_index == 4:
        return (np.asarray([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]], dtype=np.float32),
                np.asarray([0., 0., -float((raw or {}).get("up_camera_offset_m", 0.))], dtype=np.float32))
    else:
        rotation = np.eye(3, dtype=np.float32)
    translation = camera_offsets_body(raw)[camera_index].astype(np.float32)
    return rotation, translation


def _observe_into_graph(raw: Mapping[str, Any], detector: GroundingDINODetector,
                        builder: ConceptGraphBuilder, target: str, step: int,
                        *, multiview_detection: bool = False, vertical_detection: bool = False,
                        target_matcher: TargetImageMatcher | None = None,
                        target_label: str | None = None,
                        evidence_aware: bool = False, crop_encoder=None) -> dict[str, Any]:
    rgb_values = raw.get("rgb") or []
    depth_values = raw.get("depth") or []
    if not rgb_values or not depth_values:
        raise RuntimeError("simulator observation has no RGB-D camera data")
    state = raw.get("state") or raw.get("sensors", {}).get("state", {})
    position = np.asarray(state.get("position", []), dtype=np.float32)
    quaternion = np.asarray(state.get("orientation", state.get("quaternionr", [])), dtype=np.float32)
    if position.shape != (3,) or quaternion.shape != (4,):
        raise RuntimeError("simulator observation has invalid pose")
    detections: list[dict[str, Any]] = []
    candidate_evidence: dict[str, dict[str, Any]] = {}
    camera_limit = min(len(rgb_values), len(depth_values), 5 if evidence_aware else 4 if vertical_detection else 3 if multiview_detection else 1)
    for camera_index in range(camera_limit):
        rgb = _decode_rgb(rgb_values[camera_index])
        depth = np.asarray(depth_values[camera_index], dtype=np.float32)
        if depth.ndim == 3:
            depth = depth[..., 0]
        camera_rotation, camera_translation = _camera_extrinsics(camera_index, raw)
        frame = UAVFrame(
            rgb=rgb, depth=depth, position=position, quaternion_xyzw=quaternion,
            step=int(raw.get("step", step)),
            metadata={
                "object_name": target, "description": target,
                "camera_id": str(camera_index), "cam_R": camera_rotation.tolist(),
                "cam_t": camera_translation.tolist(),
            },
        )
        camera_detections = detector.detect(rgb, target=target, top_k=12, target_only=False)
        image_ranked: list[dict[str, Any]] = []
        embeddings = (crop_encoder.encode_boxes(rgb, [d.bbox_xyxy for d in camera_detections])
                      if crop_encoder is not None else [None] * len(camera_detections))
        for detection, embedding in zip(camera_detections, embeddings):
            image_score = None
            if target_matcher is not None:
                embedding = target_matcher.encode_crop(rgb, detection.bbox_xyxy)
                image_score = target_matcher.score(embedding)
            try:
                node_id = builder.add_detection(frame, detection, visual_embedding=embedding)
                if node_id:
                    crop = TargetImageMatcher._crop(rgb, list(detection.bbox_xyxy))
                    encoded = JsonLLMPlanner._image_payload(crop) if crop is not None else None
                    if encoded:
                        candidate_evidence[node_id] = {
                            "image": encoded, "camera_id": str(camera_index), "step": frame.step,
                            "bbox_xyxy": list(detection.bbox_xyxy),
                        }
                        if evidence_aware:
                            x1, y1, x2, y2 = detection.bbox_xyxy
                            pad = .35 * max(x2 - x1, y2 - y1)
                            context = TargetImageMatcher._crop(rgb, [x1-pad, y1-pad, x2+pad, y2+pad])
                            candidate_evidence[node_id]["context_image"] = JsonLLMPlanner._image_payload(context) if context is not None else None
            except (ValueError, IndexError, TypeError):
                continue
            payload = detection.to_dict() if hasattr(detection, "to_dict") else dict(detection)
            payload["camera_id"] = str(camera_index)
            if image_score is not None:
                payload["target_image_similarity"] = round(float(image_score), 4)
                image_ranked.append({"detection": detection, "embedding": embedding,
                                     "score": float(image_score)})
            detections.append(payload)
        # Add only the best image-ranked proposal as a target-labelled node.
        # The score is intentionally relative to the frame's DINO proposals;
        # CLIP's absolute similarity is not instance-discriminative enough to
        # authorize every high-scoring crop.
        if image_ranked and target_matcher is not None and target_label:
            image_ranked.sort(key=lambda item: item["score"], reverse=True)
            best = image_ranked[0]
            second = image_ranked[1]["score"] if len(image_ranked) > 1 else None
            score = float(best["score"])
            margin = score - float(second) if second is not None else 0.0
            # A single proposal has no image-based negative, so do not turn it
            # into a target solely because CLIP produced a high generic score.
            if score >= 0.58 and second is not None and margin >= 0.015:
                detection = best["detection"]
                target_detection = {
                    "bbox_xyxy": list(detection.bbox_xyxy),
                    "label": str(target_label).lower(),
                    "confidence": max(float(detection.confidence), min(0.99, score)),
                    "phrase": f"target_image_match:{score:.3f}",
                }
                try:
                    reference_node_id = builder.add_detection(
                        frame, target_detection,
                        caption=f"image-conditioned target ({score:.3f})",
                        evidence={"target_image_similarity": round(score, 4),
                                  "target_image_margin": round(margin, 4)},
                        visual_embedding=best["embedding"],
                    )
                    if reference_node_id:
                        proposal_crop = TargetImageMatcher._crop(rgb, list(detection.bbox_xyxy))
                        proposal_image = JsonLLMPlanner._image_payload(proposal_crop) if proposal_crop is not None else None
                        if proposal_image is not None:
                            candidate_evidence[reference_node_id] = {
                                "image": proposal_image, "camera_id": str(camera_index),
                                "step": frame.step, "bbox_xyxy": list(detection.bbox_xyxy),
                                "source": "reference_ranked_observed_detection",
                            }
                except (ValueError, IndexError, TypeError):
                    pass
    if evidence_aware:
        builder.prune_stale_tentative(step, max_age=12)
    graph = builder.finalize(near_distance=30.0).to_dict()
    return {
        "graph": graph,
        "pose": [float(v) for v in position],
        "raw": raw,
        "detection_count": len(detections),
        "detections": detections,
        "candidate_evidence": candidate_evidence,
        "target_image": str(target_matcher.reference_path) if target_matcher else None,
    }


def _inject_diagnostic_oracle_candidate(observation: dict[str, Any], task: Mapping[str, Any]) -> dict[str, Any]:
    """Add an evaluator-goal node for an explicitly marked diagnostic run.

    This is an upper-bound experiment for map recall. It must never be enabled
    in a benchmark policy run because the goal pose is evaluator-only data.
    """
    goal_pose = task.get("goal_pose", {})
    goal = goal_pose.get("goal_position") if isinstance(goal_pose, Mapping) else None
    goal = goal or task.get("goal_position") or task.get("object_position")
    if not isinstance(goal, (list, tuple)) or len(goal) < 3:
        raise ValueError("diagnostic oracle candidate requires task.goal_position")
    point = [float(goal[index]) for index in range(3)]
    category = str(task.get("category") or task.get("goal_true_name") or "target")
    description = str(task.get("description") or task.get("Landmark") or category)
    raw = observation.get("raw", {})
    try:
        observation_count = max(3, int(raw.get("step", 0)) + 3)
    except (TypeError, ValueError):
        observation_count = 3
    nodes = observation.setdefault("graph", {}).setdefault("nodes", [])
    nodes[:] = [node for node in nodes
                if str(node.get("node_id", "")) != "diagnostic_oracle_target"]
    nodes.append({
        "node_id": "diagnostic_oracle_target",
        "label": category,
        "caption": description[:240],
        "centroid": point,
        "bbox_min": point,
        "bbox_max": point,
        "confidence": 1.0,
        "observations": observation_count,
        "state": "confirmed",
        "localization_uncertainty": 0.0,
        "metadata": {"diagnostic": "oracle_candidate", "step": observation_count,
                      "semantic_evidence": {
            "target_lifecycle": "verified",
        }},
    })
    observation["diagnostic_oracle_candidate"] = {
        "node_id": "diagnostic_oracle_target",
        "position": point,
        "label": category,
    }
    return observation
