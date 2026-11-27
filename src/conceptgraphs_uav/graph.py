from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np

from .frame import UAVFrame
from .geometry import (
    axis_aligned_bbox,
    bbox_iou_3d,
    project_depth_bbox_to_world,
    project_depth_mask_to_world,
    project_depth_to_world,
    quaternion_xyzw_to_rotation,
)


@dataclass
class ConceptNode:
    node_id: str
    label: str
    caption: str
    centroid: List[float]
    bbox_min: List[float]
    bbox_max: List[float]
    observations: int = 1
    confidence: float = 1.0
    visual_embedding: List[float] = field(default_factory=list)
    state: str = "tentative"
    centroid_history: List[List[float]] = field(default_factory=list)
    bbox_min_history: List[List[float]] = field(default_factory=list)
    bbox_max_history: List[List[float]] = field(default_factory=list)
    centroid_std: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    localization_uncertainty: float = 0.0
    viewpoint_count: int = 1
    metadata: Dict[str, Any] = field(default_factory=dict)


class SceneGraph:
    def __init__(self) -> None:
        self.graph = nx.Graph()
        self.evidence_aware = False

    def add_or_update_node(
        self,
        node: ConceptNode,
        merge_iou: float = 0.15,
        association_threshold: float = 0.62,
    ) -> str:
        match_id, association = self._find_match(
            node, merge_iou=merge_iou, association_threshold=association_threshold
        )
        if match_id is None:
            self.graph.add_node(node.node_id, **asdict(node))
            return node.node_id

        current = self.graph.nodes[match_id]
        count = int(current["observations"])
        new_count = count + 1
        centroid_history = _append_history(
            current.get("centroid_history") or [current["centroid"]],
            node.centroid,
        )
        bbox_min_history = _append_history(
            current.get("bbox_min_history") or [current["bbox_min"]],
            node.bbox_min,
        )
        bbox_max_history = _append_history(
            current.get("bbox_max_history") or [current["bbox_max"]],
            node.bbox_max,
        )
        centroids = np.asarray(centroid_history, dtype=np.float32)
        robust_center = np.median(centroids, axis=0)
        centroid_std = np.std(centroids, axis=0)
        # Percentile bounds prevent one background-depth observation from
        # permanently inflating an object's 3-D extent.
        robust_min = np.percentile(np.asarray(bbox_min_history, dtype=np.float32), 20, axis=0)
        robust_max = np.percentile(np.asarray(bbox_max_history, dtype=np.float32), 80, axis=0)
        current["centroid"] = robust_center.round(4).tolist()
        current["bbox_min"] = np.minimum(robust_min, robust_center).round(4).tolist()
        current["bbox_max"] = np.maximum(robust_max, robust_center).round(4).tolist()
        current["centroid_history"] = centroid_history
        current["bbox_min_history"] = bbox_min_history
        current["bbox_max_history"] = bbox_max_history
        current["centroid_std"] = centroid_std.round(4).tolist()
        current["localization_uncertainty"] = round(float(np.linalg.norm(centroid_std)), 4)
        current["viewpoint_count"] = _viewpoint_count(
            current.get("metadata", {}).get("viewpoint_history", []),
            node.metadata.get("viewpoint"),
        )
        current["observations"] = new_count
        current["confidence"] = max(float(current["confidence"]), float(node.confidence))
        current["state"] = "confirmed" if new_count >= 3 else "tentative"
        current["last_seen_step"] = int(node.metadata.get("step", -1))
        current["association_score"] = round(float(association), 4)
        current["visual_embedding"] = _merge_embeddings(
            current.get("visual_embedding", []), node.visual_embedding, count
        )
        incoming_metadata = node.metadata if isinstance(node.metadata, dict) else {}
        current_metadata = current.setdefault("metadata", {})
        current_camera_support = current_metadata.get("camera_support", [])
        incoming_camera_support = incoming_metadata.get("camera_support", [])
        if isinstance(current_camera_support, str):
            current_camera_support = [current_camera_support]
        if isinstance(incoming_camera_support, str):
            incoming_camera_support = [incoming_camera_support]
        camera_support = sorted({
            str(camera_id)
            for camera_id in [*current_camera_support, *incoming_camera_support]
            if str(camera_id)
        })
        if camera_support:
            current_metadata["camera_support"] = camera_support
        viewpoint_history = list(current_metadata.get("viewpoint_history", []))
        incoming_viewpoint = incoming_metadata.get("viewpoint")
        if incoming_viewpoint is not None:
            viewpoint_history = _append_history(viewpoint_history, incoming_viewpoint, max_items=20)
            current_metadata["viewpoint_history"] = viewpoint_history
        incoming_evidence = incoming_metadata.get("semantic_evidence", {})
        if isinstance(incoming_evidence, dict) and incoming_evidence.get("target_lifecycle"):
            current_evidence = current_metadata.get("semantic_evidence", {})
            merged_evidence = dict(current_evidence) if isinstance(current_evidence, dict) else {}
            merged_evidence.update(incoming_evidence)
            # A close provisional observation becomes navigable only after it
            # has been geometrically merged across three observations.
            if (
                merged_evidence.get("target_lifecycle") == "provisional"
                and new_count >= 3
            ):
                merged_evidence["target_lifecycle"] = "verified"
            current_metadata["semantic_evidence"] = merged_evidence
        if node.caption and node.caption not in current.get("caption", ""):
            current["caption"] = f"{current['caption']} | {node.caption}" if current.get("caption") else node.caption
        return match_id

    def prune_stale_tentative(self, current_step: int, max_age: int = 25) -> List[str]:
        """Remove old single-view hypotheses; confirmed objects remain mapped."""
        removed = []
        for node_id, node in list(self.graph.nodes(data=True)):
            last_seen = int(node.get("last_seen_step", node.get("metadata", {}).get("step", current_step)))
            if node.get("state", "tentative") == "tentative" and current_step - last_seen > max_age:
                self.graph.remove_node(node_id)
                removed.append(str(node_id))
        return removed

    def rebuild_spatial_edges(self, near_distance: float = 12.0) -> None:
        self.graph.remove_edges_from(list(self.graph.edges()))
        nodes = list(self.graph.nodes(data=True))
        for index, (src_id, src) in enumerate(nodes):
            src_center = np.asarray(src["centroid"], dtype=np.float32)
            for dst_id, dst in nodes[index + 1 :]:
                dst_center = np.asarray(dst["centroid"], dtype=np.float32)
                distance = float(np.linalg.norm(src_center - dst_center))
                if distance <= near_distance:
                    delta = dst_center - src_center
                    if abs(float(delta[2])) > max(abs(float(delta[0])), abs(float(delta[1]))):
                        direction = "above" if delta[2] < 0 else "below"
                    elif abs(float(delta[0])) >= abs(float(delta[1])):
                        direction = "in_front_of" if delta[0] > 0 else "behind"
                    else:
                        direction = "right_of" if delta[1] > 0 else "left_of"
                    self.graph.add_edge(src_id, dst_id, relation="near", directional_relation=direction, distance=distance)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": [dict(data) for _, data in self.graph.nodes(data=True)],
            "edges": [
                {"source": src, "target": dst, **dict(data)}
                for src, dst, data in self.graph.edges(data=True)
            ],
        }

    def _find_match(
        self, node: ConceptNode, merge_iou: float, association_threshold: float
    ) -> Tuple[Optional[str], float]:
        node_min = np.asarray(node.bbox_min, dtype=np.float32)
        node_max = np.asarray(node.bbox_max, dtype=np.float32)
        node_center = np.asarray(node.centroid, dtype=np.float32)
        best_id, best_score = None, -1.0
        for node_id, current in self.graph.nodes(data=True):
            if not _labels_compatible(str(current.get("label", "")), node.label):
                continue
            cur_min = np.asarray(current["bbox_min"], dtype=np.float32)
            cur_max = np.asarray(current["bbox_max"], dtype=np.float32)
            cur_center = np.asarray(current["centroid"], dtype=np.float32)
            center_distance = float(np.linalg.norm(cur_center - node_center))
            iou = bbox_iou_3d(cur_min, cur_max, node_min, node_max)
            if self.evidence_aware:
                # Close same-class objects are not interchangeable. Require
                # intersecting extents or a small localization discrepancy;
                # image similarity alone cannot merge adjacent identical props.
                extent = min(float(np.linalg.norm(cur_max - cur_min)),
                             float(np.linalg.norm(node_max - node_min)))
                if iou < .05 and center_distance > max(.6, min(1.5, extent * .5)):
                    continue
            # A visual match never overrides a wildly inconsistent 3-D pose.
            if center_distance > 12.0 and iou < merge_iou:
                continue
            observations = int(current.get("observations", 1))
            if observations >= 2 and center_distance > 6.0 and iou < merge_iou:
                # Once a node has two compatible views, a later detection far
                # from its stable center is more likely another instance or a
                # background-depth projection than the same object.
                continue
            spatial = max(iou, float(np.exp(-center_distance / 5.0)))
            visual = _cosine_similarity(current.get("visual_embedding", []), node.visual_embedding)
            # Labels are already gated above; visual evidence becomes important
            # when a detector box contains variable amounts of background.
            score = 0.50 * spatial + 0.40 * visual + 0.10
            if score > best_score:
                best_id, best_score = str(node_id), float(score)
        if best_score >= association_threshold:
            return best_id, best_score
        return None, best_score


class ConceptGraphBuilder:
    def __init__(
        self,
        fov_degrees: float = 90.0,
        point_stride: int = 8,
        max_depth: float = 80.0,
        merge_iou: float = 0.15,
        association_threshold: float = 0.62,
    ) -> None:
        self.fov_degrees = fov_degrees
        self.point_stride = point_stride
        self.max_depth = max_depth
        self.merge_iou = merge_iou
        self.association_threshold = association_threshold
        self.scene_graph = SceneGraph()
        self._next_node_index = 0

    def add_frame(
        self,
        frame: UAVFrame,
        label: Optional[str] = None,
        caption: Optional[str] = None,
        confidence: float = 1.0,
    ) -> str:
        points = project_depth_to_world(
            depth=frame.depth,
            position=frame.position,
            quaternion_xyzw=frame.quaternion_xyzw,
            fov_degrees=self.fov_degrees,
            stride=self.point_stride,
            max_depth=self.max_depth,
        )
        bbox_min, bbox_max = axis_aligned_bbox(points)
        centroid = points.mean(axis=0) if len(points) else frame.position
        node = ConceptNode(
            node_id=f"node_{self._next_node_index:06d}",
            label=label or frame.metadata.get("object_name") or "unknown",
            caption=caption or frame.metadata.get("description") or "",
            centroid=np.asarray(centroid, dtype=np.float32).round(4).tolist(),
            bbox_min=np.asarray(bbox_min, dtype=np.float32).round(4).tolist(),
            bbox_max=np.asarray(bbox_max, dtype=np.float32).round(4).tolist(),
            confidence=float(confidence),
            centroid_history=[np.asarray(centroid, dtype=np.float32).round(4).tolist()],
            bbox_min_history=[np.asarray(bbox_min, dtype=np.float32).round(4).tolist()],
            bbox_max_history=[np.asarray(bbox_max, dtype=np.float32).round(4).tolist()],
            metadata={
                "step": frame.step,
                "viewpoint": frame.position.astype(np.float32).round(4).tolist(),
                "viewpoint_history": [frame.position.astype(np.float32).round(4).tolist()],
                **frame.metadata,
            },
        )
        self._next_node_index += 1
        return self.scene_graph.add_or_update_node(
            node, merge_iou=self.merge_iou, association_threshold=self.association_threshold
        )

    def add_detection(
        self,
        frame: UAVFrame,
        detection: Any,
        caption: Optional[str] = None,
        evidence: Optional[Dict[str, Any]] = None,
        mask: Optional[np.ndarray] = None,
        visual_embedding: Optional[Sequence[float]] = None,
    ) -> Optional[str]:
        """Add one object-level detection to the scene graph using bbox depth."""
        if hasattr(detection, "bbox_xyxy"):
            bbox_xyxy = detection.bbox_xyxy
            label = detection.label
            confidence = float(detection.confidence)
            phrase = getattr(detection, "phrase", "")
        else:
            bbox_xyxy = detection.get("bbox_xyxy") or detection.get("bbox")
            label = detection.get("label", "object")
            confidence = float(detection.get("confidence", 1.0))
            phrase = detection.get("phrase", "")

        if mask is not None:
            points = project_depth_mask_to_world(
                depth=frame.depth,
                mask=np.asarray(mask, dtype=bool),
                position=frame.position,
                quaternion_xyzw=frame.quaternion_xyzw,
                fov_degrees=self.fov_degrees,
                stride=max(1, self.point_stride // 4),
                max_depth=self.max_depth,
            )
        else:
            points = project_depth_bbox_to_world(
                depth=frame.depth,
                bbox_xyxy=np.asarray(bbox_xyxy, dtype=np.float32),
                position=frame.position,
                quaternion_xyzw=frame.quaternion_xyzw,
                fov_degrees=self.fov_degrees,
                stride=max(1, self.point_stride // 4),
                max_depth=self.max_depth,
            )
        # Projectors assume their pixels belong to a front-facing camera at the
        # body origin.  GraphWM records each camera's rigid transform in frame
        # metadata, so apply it before graph association.  This makes left and
        # right RGB-D observations land in their actual reachable world sector
        # instead of being folded into the forward view.
        camera_rotation = frame.metadata.get("cam_R")
        camera_translation = frame.metadata.get("cam_t")
        if len(points) and camera_rotation is not None and camera_translation is not None:
            try:
                body_rotation = quaternion_xyzw_to_rotation(frame.quaternion_xyzw)
                camera_rotation = np.asarray(camera_rotation, dtype=np.float32).reshape(3, 3)
                camera_translation = np.asarray(camera_translation, dtype=np.float32).reshape(3)
                body_points = (points - frame.position) @ body_rotation
                body_points = body_points @ camera_rotation.T + camera_translation
                points = body_points @ body_rotation.T + frame.position
            except (TypeError, ValueError):
                # Invalid optional metadata must not make a single detector
                # result abort the full navigation episode.
                pass
        if len(points) == 0:
            return None

        bbox_min, bbox_max = axis_aligned_bbox(points)
        centroid = np.median(points, axis=0)
        node = ConceptNode(
            node_id=f"node_{self._next_node_index:06d}",
            label=label,
            caption=caption or phrase or frame.metadata.get("description") or "",
            centroid=np.asarray(centroid, dtype=np.float32).round(4).tolist(),
            bbox_min=np.asarray(bbox_min, dtype=np.float32).round(4).tolist(),
            bbox_max=np.asarray(bbox_max, dtype=np.float32).round(4).tolist(),
            confidence=confidence,
            visual_embedding=_normalise_embedding(visual_embedding),
            state="tentative",
            centroid_history=[np.asarray(centroid, dtype=np.float32).round(4).tolist()],
            bbox_min_history=[np.asarray(bbox_min, dtype=np.float32).round(4).tolist()],
            bbox_max_history=[np.asarray(bbox_max, dtype=np.float32).round(4).tolist()],
            metadata={
                "step": frame.step,
                "viewpoint": frame.position.astype(np.float32).round(4).tolist(),
                "viewpoint_history": [frame.position.astype(np.float32).round(4).tolist()],
                "bbox_2d": [float(v) for v in bbox_xyxy],
                "detector": "groundingdino",
                "phrase": phrase,
                "semantic_evidence": evidence or {},
                "geometry_source": "sam_mask" if mask is not None else "bbox_depth",
                "mask_area": int(np.count_nonzero(mask)) if mask is not None else None,
                **frame.metadata,
                "camera_support": [str(frame.metadata.get("camera_id", "front"))],
            },
        )
        self._next_node_index += 1
        return self.scene_graph.add_or_update_node(
            node, merge_iou=self.merge_iou, association_threshold=self.association_threshold
        )

    def add_detection_with_position(
        self,
        label: str,
        confidence: float,
        centroid: Sequence[float],
        visual_embedding: Optional[Sequence[float]] = None,
        step: int = 0,
        viewpoint: Optional[Sequence[float]] = None,
        bbox_2d: Optional[Sequence[float]] = None,
        evidence: Optional[Dict[str, Any]] = None,
        caption: str = "",
        phrase: str = "",
        camera_id: str = "front",
    ) -> Optional[str]:
        """Add a detection node with an externally-computed 3-D position.

        This bypasses depth projection entirely and is used when depth is
        unavailable or corrupted (e.g. offline replay of pre-recorded data).
        """
        centroid_f = np.asarray(centroid, dtype=np.float32)
        # Small bounding box around the centroid so IoU-based merging still works
        half_extent = 1.5
        delta = np.array([half_extent, half_extent, half_extent], dtype=np.float32)
        bbox_min = centroid_f - delta
        bbox_max = centroid_f + delta

        node = ConceptNode(
            node_id=f"node_{self._next_node_index:06d}",
            label=label,
            caption=caption or phrase or "",
            centroid=centroid_f.round(4).tolist(),
            bbox_min=bbox_min.round(4).tolist(),
            bbox_max=bbox_max.round(4).tolist(),
            confidence=float(confidence),
            visual_embedding=_normalise_embedding(visual_embedding),
            state="tentative",
            centroid_history=[centroid_f.round(4).tolist()],
            bbox_min_history=[bbox_min.round(4).tolist()],
            bbox_max_history=[bbox_max.round(4).tolist()],
            metadata={
                "step": int(step),
                "viewpoint": (np.asarray(viewpoint, dtype=np.float32).round(4).tolist()
                              if viewpoint is not None else []),
                "viewpoint_history": (
                    [np.asarray(viewpoint, dtype=np.float32).round(4).tolist()]
                    if viewpoint is not None else []
                ),
                "bbox_2d": [float(v) for v in (bbox_2d or [])],
                "detector": "groundingdino",
                "phrase": phrase,
                "semantic_evidence": evidence or {},
                "geometry_source": "pose_proxy",
                "camera_support": [camera_id],
            },
        )
        self._next_node_index += 1
        return self.scene_graph.add_or_update_node(
            node, merge_iou=self.merge_iou, association_threshold=self.association_threshold
        )

    def prune_stale_tentative(self, current_step: int, max_age: int = 25) -> List[str]:
        return self.scene_graph.prune_stale_tentative(current_step, max_age=max_age)

    def finalize(self, near_distance: float = 12.0) -> SceneGraph:
        self.scene_graph.rebuild_spatial_edges(near_distance=near_distance)
        return self.scene_graph


def _weighted_average(old_value: List[float], new_value: List[float], old_count: int) -> List[float]:
    old = np.asarray(old_value, dtype=np.float32)
    new = np.asarray(new_value, dtype=np.float32)
    return ((old * old_count + new) / (old_count + 1)).round(4).tolist()


def _append_history(
    history: Sequence[Sequence[float]],
    value: Sequence[float],
    max_items: int = 12,
) -> List[List[float]]:
    result = [np.asarray(item, dtype=np.float32).round(4).tolist() for item in history]
    result.append(np.asarray(value, dtype=np.float32).round(4).tolist())
    return result[-max(1, int(max_items)):]


def _viewpoint_count(history: Sequence[Sequence[float]], incoming: Optional[Sequence[float]]) -> int:
    points = [np.asarray(item, dtype=np.float32) for item in history]
    if incoming is not None:
        points.append(np.asarray(incoming, dtype=np.float32))
    selected: List[np.ndarray] = []
    for point in points:
        if not selected or all(float(np.linalg.norm(point - existing)) >= 1.0 for existing in selected):
            selected.append(point)
    return max(1, len(selected))


def _normalise_embedding(values: Optional[Sequence[float]]) -> List[float]:
    if values is None:
        return []
    vector = np.asarray(values, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(vector))
    return (vector / norm).astype(np.float32).tolist() if norm > 1e-8 else []


def _merge_embeddings(old_values: Sequence[float], new_values: Sequence[float], old_count: int) -> List[float]:
    if not old_values:
        return _normalise_embedding(new_values)
    if not new_values:
        return _normalise_embedding(old_values)
    old = np.asarray(old_values, dtype=np.float32)
    new = np.asarray(new_values, dtype=np.float32)
    if old.shape != new.shape:
        return _normalise_embedding(old)
    return _normalise_embedding((old * old_count + new) / (old_count + 1))


def _cosine_similarity(first: Sequence[float], second: Sequence[float]) -> float:
    if not first or not second:
        # Geometry can still associate observations before CLIP is enabled.
        return 0.5
    a, b = np.asarray(first, dtype=np.float32), np.asarray(second, dtype=np.float32)
    if a.shape != b.shape:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0


def _labels_compatible(first: str, second: str) -> bool:
    first, second = first.strip().lower(), second.strip().lower()
    if first == second:
        return True
    aliases = {
        "bus stop": {"bus shelter", "bus station"},
        "traffic light": {"traffic signal", "stoplight"},
        "caravan": {"camper trailer", "travel trailer", "mobile home trailer"},
    }
    return second in aliases.get(first, set()) or first in aliases.get(second, set())
