"""Persistent semantic map view built from UAV_ON ConceptGraph JSON."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import re
from typing import Any, Iterable, Mapping


_FIRST_FAILURE_BLOCK_REASONS = {
    "depth_unknown_or_insufficient",
    "no_connected_route",
    "no_progress",
    "swept_volume_blocked",
    "vertical_clearance_blocked",
}


def _xyz(value: Any) -> tuple[float, float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) < 3:
        return None
    try:
        point = tuple(float(value[i]) for i in range(3))
    except (TypeError, ValueError):
        return None
    return point if all(math.isfinite(v) for v in point) else None


def _tokens(text: str) -> set[str]:
    aliases = {
        "textile": "cloth", "fabric": "cloth", "drapery": "cloth",
        "curtain": "cloth", "cover": "cloth",
        "planter": "pot", "flowerpot": "pot", "vase": "vase",
        "potted": "pot", "planters": "pot", "pots": "pot",
        "jug": "basket", "pitcher": "vase", "carafe": "vase",
        "shrub": "bush", "shrubs": "bush",
        "logs": "log", "leaves": "leaf", "foliage": "leaf",
        "placard": "sign", "board": "sign", "billboard": "sign",
        "mug": "cup", "tumbler": "cup",
        "basket": "basket", "baskets": "basket",
        "wooden": "wood", "timber": "wood",
    }
    result = set()
    for token in re.findall(r"[a-z0-9]+", text.lower()):
        if len(token) <= 2:
            continue
        normalized = aliases.get(token, token)
        # Task captions often describe plural parts ("logs", "posts", and
        # "flowers") while detector labels are singular category names.  A
        # conservative regular-plural rule improves recall without changing
        # words such as grass, glass, or bus.
        if (normalized.endswith("s") and len(normalized) > 4
                and not normalized.endswith(("ss", "us", "is"))):
            normalized = normalized[:-1]
        result.add(normalized)
        if token == "jug":
            # FantasyCity uses both jug-like vessels and coarse wicker
            # containers. Preserve this historic alias while also matching
            # the Vase category used by the BaseTasks evaluator.
            result.update(("basket", "vase"))
    return result


@dataclass
class MapView:
    """Compact, policy-facing map. It contains only observed nodes/regions."""

    pose: tuple[float, float, float]
    nodes: list[dict[str, Any]]
    regions: list[dict[str, Any]]
    target_candidates: list[dict[str, Any]]
    visited_regions: dict[str, int] = field(default_factory=dict)
    scan_complete: bool = False
    confirmed_target_id: str | None = None
    # A semantically confirmed target that still needs geometric approach.
    # This is separate from ``confirmed_target_id`` because semantic evidence
    # alone does not imply the simulator task's success radius was reached.
    active_target_id: str | None = None
    active_region_id: str | None = None
    reobserve_attempts: int = 0
    map_step: int = 0
    motion_feedback: dict[str, Any] = field(default_factory=dict)
    edges: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class GlobalMapMemory:
    """Merge graph snapshots and maintain exploration state across decisions.

    The ConceptGraph is the source of geometric truth. This class adds a small
    exploration ledger; it does not infer free space or claim unknown areas are
    traversable.
    """

    def __init__(self, cell_size_m: float = 30.0, target_confidence: float = 0.25,
                 max_exploration_distance_m: float = 15.0,
                 min_confirmation_observations: int = 2,
                 single_view_confirmation_confidence: float = 0.50,
                 max_reobservations: int = 2, spatial_navigation_cooldowns: bool = False,
                 evidence_aware: bool = False):
        if cell_size_m <= 0:
            raise ValueError("cell_size_m must be positive")
        self.cell_size_m = float(cell_size_m)
        self.target_confidence = float(target_confidence)
        if max_exploration_distance_m <= 0:
            raise ValueError("max_exploration_distance_m must be positive")
        self.max_exploration_distance_m = float(max_exploration_distance_m)
        self.spatial_navigation_cooldowns = bool(spatial_navigation_cooldowns)
        self.evidence_aware = bool(evidence_aware)
        if int(min_confirmation_observations) < 1:
            raise ValueError("min_confirmation_observations must be positive")
        if not 0.0 <= float(single_view_confirmation_confidence) <= 1.0:
            raise ValueError("single_view_confirmation_confidence must be in [0, 1]")
        self.min_confirmation_observations = int(min_confirmation_observations)
        self.single_view_confirmation_confidence = float(single_view_confirmation_confidence)
        self.visited_regions: dict[str, int] = {}
        self.region_failures: dict[str, int] = {}
        self.region_failure_reasons: dict[str, dict[str, int]] = {}
        self.blocked_regions: dict[str, str] = {}
        self.scan_complete = False
        self.target_attempts: dict[str, int] = {}
        self.target_navigation_failures: dict[str, int] = {}
        self.blocked_targets: dict[str, str] = {}
        self.confirmed_target_id: str | None = None
        self.active_target_id: str | None = None
        self.active_region_id: str | None = None
        self.navigation_cooldowns: dict[str, dict[str, Any]] = {}
        self.instance_exclusions: list[dict[str, Any]] = []
        if int(max_reobservations) < 0:
            raise ValueError("max_reobservations must be non-negative")
        self.max_reobservations = int(max_reobservations)
        self.reobserve_attempts = 0
        self.map_step = 0
        self.motion_feedback: dict[str, Any] = {
            "last_actions": [], "turn_streak": 0, "translation_m": 0.0,
            "turn_actions": 0, "action_count": 0, "collision_count": 0,
            "reward_sum": 0.0,
            "last_skill_outcome": None,
        }

    def record_motion_feedback(
        self, *, action: str, progress_m: float, reward: float, collision: bool = False,
        displacement_m: float | None = None,
    ) -> None:
        """Keep bounded online action feedback for the next planner decision."""
        progress = float(progress_m)
        self.motion_feedback["action_count"] += 1
        is_turn = str(action) in {"rotl", "rotr", "turnleft", "turnright"}
        if is_turn:
            self.motion_feedback["turn_streak"] += 1
            self.motion_feedback["turn_actions"] += 1
        else:
            self.motion_feedback["turn_streak"] = 0
            self.motion_feedback["translation_m"] += max(
                0.0, float(displacement_m) if displacement_m is not None else progress
            )
        self.motion_feedback["collision_count"] += int(bool(collision))
        self.motion_feedback["reward_sum"] = round(
            float(self.motion_feedback["reward_sum"]) + float(reward), 4
        )
        actions = self.motion_feedback["last_actions"]
        actions.append({
            "action": str(action), "progress_m": round(progress, 3),
            "reward": round(float(reward), 3), "collision": bool(collision),
        })
        self.motion_feedback["last_actions"] = actions[-8:]

    def record_skill_feedback(
        self, *, skill: str, reward: float, success: bool, collision: bool
    ) -> None:
        """Expose the terminal skill reward separately from motion rewards."""
        self.motion_feedback["last_skill_outcome"] = {
            "skill": str(skill), "reward": round(float(reward), 3),
            "success": bool(success), "collision": bool(collision),
        }

    def mark_scan_complete(self) -> None:
        self.scan_complete = True

    def mark_region_visited(self, region_id: str) -> None:
        self.visited_regions[region_id] = self.visited_regions.get(region_id, 0) + 1
        self.region_failures.pop(region_id, None)
        self.region_failure_reasons.pop(region_id, None)

    def record_region_failure(
        self, region_id: str, *, collision: bool = False, reason: str | None = None
    ) -> None:
        """Track failed execution without counting the region as explored.

        Collisions and explicit no-route/no-progress safety outcomes block the
        region immediately for this episode. Other non-collision failures need
        two observations before blocking, preserving a retry for transient
        execution failures.
        """
        if reason == "escape_progress" and not collision:
            # Its bounded action window is maintained by NavigationProgress.
            return
        if reason == "partial_progress" and not collision:
            # A bounded route segment succeeded; it is neither a visit to the
            # final region nor a navigation failure. Consecutive failures reset.
            self.region_failures.pop(region_id, None)
            self.region_failure_reasons.pop(region_id, None)
            return
        failures = self.region_failures.get(region_id, 0) + 1
        self.region_failures[region_id] = failures
        reason_key = str(reason or "execution_failure")[:80]
        reasons = self.region_failure_reasons.setdefault(region_id, {})
        reasons[reason_key] = reasons.get(reason_key, 0) + 1
        if collision or reason_key in _FIRST_FAILURE_BLOCK_REASONS or failures >= 2:
            self.blocked_regions[region_id] = (
                "collision" if collision else reason_key if failures == 1
                and reason_key in _FIRST_FAILURE_BLOCK_REASONS
                else f"repeated_{reason_key}"
            )

    def record_target_confirmation(self, node_id: str, confirmed: bool) -> None:
        self.target_attempts[node_id] = self.target_attempts.get(node_id, 0) + 1
        self.target_navigation_failures.pop(node_id, None)
        if confirmed:
            self.confirmed_target_id = node_id

    def record_target_navigation_failure(self, node_id: str) -> int:
        failures = self.target_navigation_failures.get(node_id, 0) + 1
        self.target_navigation_failures[node_id] = failures
        return failures

    def block_target(self, node_id: str, reason: str) -> None:
        """Exclude a geometrically unapproachable candidate for this episode."""
        self.blocked_targets[str(node_id)] = str(reason)[:120]
        self.blocked_regions["approach_" + str(node_id)] = str(reason)[:120]
        if self.active_target_id == node_id:
            self.clear_active_target()
        if self.confirmed_target_id == node_id:
            self.confirmed_target_id = None

    def set_active_target(self, node_id: str) -> None:
        """Keep a semantically confirmed target in the execution loop.

        The planner may otherwise remove a confirmed node and explore away
        even though the simulator has not reached its geometric success
        condition yet.
        """
        self.active_target_id = str(node_id)

    def clear_active_target(self) -> None:
        self.active_target_id = None

    def clear_active_region(self) -> None:
        self.active_region_id = None

    def defer_navigation(self, key: str, pose: Iterable[float], reason: str,
                         anchor: Iterable[float] | None = None) -> None:
        """Retry a stalled goal only after other actions and a changed position.

        Confirmation and approach aliases use the same target key. A changing
        route waypoint or another rotation cannot erase the stall evidence.
        """
        self.navigation_cooldowns[key] = {
            "until_action": int(self.motion_feedback["action_count"]) + 12,
            "pose": list(pose), "reason": reason,
            "anchor": list(anchor) if anchor is not None else None,
        }
        self.clear_active_target()
        self.clear_active_region()
        self.motion_feedback["last_navigation_stall"] = {"goal_key": key, "reason": reason}

    def navigation_deferred(self, key: str, pose: Iterable[float],
                            anchor: Iterable[float] | None = None) -> bool:
        distance = math.dist if self.evidence_aware else _distance_xy
        prefixes = ("region:frontier_", "region:active_frontier_") if self.evidence_aware else ("region:frontier_",)
        record = self.navigation_cooldowns.get(key)
        if (self.spatial_navigation_cooldowns and record is None
                and key.startswith(prefixes) and anchor is not None):
            record = next((value for name, value in self.navigation_cooldowns.items()
                           if name.startswith(prefixes) and value.get("anchor") is not None
                           and distance(value["anchor"], anchor) <= 1.0), None)
        if record is None:
            return False
        if (int(self.motion_feedback["action_count"]) >= record["until_action"]
                and distance(record["pose"], pose) >= 1.5):
            if self.navigation_cooldowns.get(key) is record:
                del self.navigation_cooldowns[key]
            return False
        return True

    def record_reobservation(self, success: bool) -> None:
        """Count bounded recovery scans without treating them as map visits."""
        if success:
            self.reobserve_attempts += 1

    def view(
        self,
        graph: Mapping[str, Any],
        pose: Iterable[float],
        target_description: str,
        *, advance_step: bool = True,
    ) -> MapView:
        position = _xyz(list(pose))
        if position is None:
            raise ValueError("pose must contain three finite world coordinates")
        raw_nodes = graph.get("nodes", [])
        if not isinstance(raw_nodes, list):
            raise ValueError("scene graph nodes must be a list")
        nodes = []
        for raw in raw_nodes:
            if not isinstance(raw, Mapping):
                continue
            centroid = _xyz(raw.get("centroid"))
            if centroid is None:
                continue
            node = {
                "node_id": str(raw.get("node_id", "")),
                "label": str(raw.get("label", "unknown")),
                "caption": str(raw.get("caption", ""))[:240],
                "centroid": list(centroid),
                # Preserve the observed 3-D extent for execution.  A detector
                # centroid can sit on the visible upper part of a tall or
                # hanging object while the evaluator's reference pose is at
                # its base.  Keeping the extent lets the motion layer choose
                # a measured vertical approach instead of treating the
                # centroid as exact ground truth.
                "bbox_min": list(_xyz(raw.get("bbox_min")) or centroid),
                "bbox_max": list(_xyz(raw.get("bbox_max")) or centroid),
                "confidence": _bounded(raw.get("confidence", 0.0)),
                "observations": max(1, _integer(raw.get("observations", 1))),
                "state": str(raw.get("state", "tentative")),
                "localization_uncertainty": max(0.0, _number(raw.get("localization_uncertainty", 0))),
                "metadata": _safe_semantic_metadata(raw.get("metadata", {})),
            }
            if self.evidence_aware:
                node["last_seen_step"] = int(raw.get("last_seen_step", node["metadata"].get("step", 0)))
            nodes.append(node)
        if advance_step:
            self.map_step += 1
        regions = self._regions(nodes, position)
        candidates = self._target_candidates(nodes, target_description, position)
        return MapView(
            pose=position,
            nodes=nodes,
            regions=regions,
            target_candidates=candidates,
            visited_regions=dict(self.visited_regions),
            scan_complete=self.scan_complete,
            confirmed_target_id=self.confirmed_target_id,
            active_target_id=self.active_target_id,
            active_region_id=self.active_region_id,
            reobserve_attempts=self.reobserve_attempts,
            map_step=self.map_step,
            motion_feedback={**self.motion_feedback,
                             "last_actions": list(self.motion_feedback["last_actions"])},
            edges=[
                {
                    "source": str(edge.get("source", edge.get("src", ""))),
                    "target": str(edge.get("target", edge.get("dst", ""))),
                    "relation": str(edge.get("relation", edge.get("directional_relation", "near"))),
                    "distance_m": round(float(edge.get("distance_m", edge.get("distance", 0.0))), 2),
                }
                for edge in graph.get("edges", [])
                if isinstance(edge, Mapping)
            ],
        )

    def _regions(self, nodes: list[dict[str, Any]], pose: tuple[float, float, float]) -> list[dict[str, Any]]:
        grouped: dict[str, list[dict[str, Any]]] = {}
        for node in nodes:
            x, y, _ = node["centroid"]
            rid = f"region_{math.floor(x / self.cell_size_m)}_{math.floor(y / self.cell_size_m)}"
            grouped.setdefault(rid, []).append(node)
        regions = []
        for rid, members in grouped.items():
            weight_sum = sum(max(0.05, n["confidence"]) for n in members)
            center = [
                sum(n["centroid"][axis] * max(0.05, n["confidence"]) for n in members) / weight_sum
                for axis in range(3)
            ]
            nearest = min(members, key=lambda n: _distance_xy(n["centroid"], pose))
            anchor = nearest["centroid"]
            dx, dy = pose[0] - anchor[0], pose[1] - anchor[1]
            length = math.hypot(dx, dy)
            waypoint = list(anchor)
            if length > 1e-6:
                offset = min(1.5, length)
                waypoint[0] += dx / length * offset
                waypoint[1] += dy / length * offset
            waypoint[2] = pose[2]
            visits = self.visited_regions.get(rid, 0)
            labels = sorted({n["label"] for n in members})
            distance = _distance_xy(center, pose)
            regions.append({
                "region_id": rid,
                "center": [round(v, 2) for v in center],
                "waypoint": [round(v, 2) for v in waypoint],
                "distance_m": round(distance, 2),
                "distance_eligible": distance <= self.max_exploration_distance_m,
                "node_ids": [n["node_id"] for n in members],
                "labels": labels[:8],
                "object_count": len(members),
                "map_quality": round(sum(n["confidence"] for n in members) / len(members), 3),
                "visit_count": visits,
                "failure_count": self.region_failures.get(rid, 0),
                "blocked": rid in self.blocked_regions,
                "block_reason": self.blocked_regions.get(rid),
                "explored_ratio": round(min(1.0, visits / 3.0), 3),
            })
        return sorted(regions, key=lambda r: (r["visit_count"], r["distance_m"], r["region_id"]))

    def _target_candidates(
        self, nodes: list[dict[str, Any]], target_description: str, pose: tuple[float, float, float]
    ) -> list[dict[str, Any]]:
        wanted = _tokens(target_description)
        found = []
        for node in nodes:
            label_tokens = _tokens(node["label"] + " " + node["caption"])
            overlap = len(wanted & label_tokens)
            exact = bool(wanted and (" ".join(sorted(wanted)) in " ".join(sorted(label_tokens))))
            if not overlap and not exact:
                continue
            if node["node_id"] in self.blocked_targets:
                continue
            if self.evidence_aware and any(
                    item["label"] == node["label"] and math.dist(item["centroid"], node["centroid"]) <= .6
                    for item in self.instance_exclusions):
                continue
            distance = math.dist(node["centroid"], pose)
            if distance > self.max_exploration_distance_m:
                continue
            evidence = node["metadata"].get("semantic_evidence", {})
            lifecycle = evidence.get("target_lifecycle", "candidate") if isinstance(evidence, Mapping) else "candidate"
            confidence = node["confidence"]
            if confidence < self.target_confidence and node["observations"] < 2:
                continue
            found.append({
                "node_id": node["node_id"],
                "label": node["label"],
                "centroid": node["centroid"],
                "bbox_min": node["bbox_min"],
                "bbox_max": node["bbox_max"],
                "vertical_extent_m": round(
                    max(0.0, float(node["bbox_max"][2] - node["bbox_min"][2])), 3
                ),
                "confidence": confidence,
                "observations": node["observations"],
                "lifecycle": lifecycle,
                "distance_m": round(distance, 2),
                "semantic_overlap": overlap,
                "uncertainty_m": node["localization_uncertainty"],
                "confirmation_attempts": self.target_attempts.get(node["node_id"], 0),
                "approach_blocked": False,
                "confirmation_ready": (
                    node["observations"] >= self.min_confirmation_observations
                    or confidence >= self.single_view_confirmation_confidence
                ),
            })
            if self.evidence_aware:
                from .target_evidence import candidate_freshness
                found[-1] = candidate_freshness({**found[-1], "last_seen_step": node["last_seen_step"]},
                                                int(self.motion_feedback["action_count"]))
                if found[-1]["stale_single_view"]:
                    found.pop()
        return sorted(found, key=lambda n: (-n["semantic_overlap"], -n["confidence"], n["distance_m"]))

    def exclude_instance(self, candidate: Mapping[str, Any]) -> None:
        """Remember a visual mismatch at a tight 3-D location across renamed nodes."""
        self.block_target(str(candidate["node_id"]), "visual_task_mismatch")
        if self.evidence_aware:
            self.instance_exclusions.append({"label": candidate["label"], "centroid": list(candidate["centroid"])})

    def save(self, path: str | Path) -> None:
        payload = {
            "schema_version": 1,
            "cell_size_m": self.cell_size_m,
            "target_confidence": self.target_confidence,
            "max_exploration_distance_m": self.max_exploration_distance_m,
            "min_confirmation_observations": self.min_confirmation_observations,
            "single_view_confirmation_confidence": self.single_view_confirmation_confidence,
            "max_reobservations": self.max_reobservations,
            "spatial_navigation_cooldowns": self.spatial_navigation_cooldowns,
            "evidence_aware": self.evidence_aware,
            "instance_exclusions": self.instance_exclusions,
            "visited_regions": self.visited_regions,
            "region_failures": self.region_failures,
            "region_failure_reasons": self.region_failure_reasons,
            "blocked_regions": self.blocked_regions,
            "scan_complete": self.scan_complete,
            "target_attempts": self.target_attempts,
            "target_navigation_failures": self.target_navigation_failures,
            "blocked_targets": self.blocked_targets,
            "confirmed_target_id": self.confirmed_target_id,
            "active_target_id": self.active_target_id,
            "active_region_id": self.active_region_id,
            "navigation_cooldowns": self.navigation_cooldowns,
            "motion_feedback": self.motion_feedback,
            "reobserve_attempts": self.reobserve_attempts,
            "map_step": self.map_step,
        }
        _atomic_json(Path(path), payload)

    @classmethod
    def load(cls, path: str | Path) -> "GlobalMapMemory":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        memory = cls(
            payload.get("cell_size_m", 30.0), payload.get("target_confidence", 0.25),
            payload.get("max_exploration_distance_m", 15.0),
            payload.get("min_confirmation_observations", 2),
            payload.get("single_view_confirmation_confidence", 0.50),
            payload.get("max_reobservations", 2),
            payload.get("spatial_navigation_cooldowns", False),
            payload.get("evidence_aware", False),
        )
        memory.visited_regions = {str(k): max(0, int(v)) for k, v in payload.get("visited_regions", {}).items()}
        memory.region_failures = {str(k): max(0, int(v)) for k, v in payload.get("region_failures", {}).items()}
        memory.region_failure_reasons = {
            str(region_id): {str(reason): max(0, int(count)) for reason, count in reasons.items()}
            for region_id, reasons in payload.get("region_failure_reasons", {}).items()
            if isinstance(reasons, Mapping)
        }
        memory.blocked_regions = {str(k): str(v) for k, v in payload.get("blocked_regions", {}).items()}
        memory.scan_complete = bool(payload.get("scan_complete", False))
        memory.target_attempts = {str(k): max(0, int(v)) for k, v in payload.get("target_attempts", {}).items()}
        memory.target_navigation_failures = {
            str(k): max(0, int(v)) for k, v in payload.get("target_navigation_failures", {}).items()
        }
        memory.blocked_targets = {str(k): str(v) for k, v in payload.get("blocked_targets", {}).items()}
        memory.confirmed_target_id = payload.get("confirmed_target_id")
        memory.active_target_id = payload.get("active_target_id")
        memory.active_region_id = payload.get("active_region_id")
        memory.navigation_cooldowns = dict(payload.get("navigation_cooldowns", {}))
        memory.instance_exclusions = list(payload.get("instance_exclusions", []))
        memory.motion_feedback.update(payload.get("motion_feedback", {}))
        memory.reobserve_attempts = max(0, int(payload.get("reobserve_attempts", 0)))
        memory.map_step = max(0, int(payload.get("map_step", 0)))
        return memory


def _safe_semantic_metadata(value: Any) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        return {}
    result = {}
    for key in ("semantic_evidence", "camera_support", "viewpoint_history", "step"):
        item = value.get(key)
        if isinstance(item, (str, int, float, bool, list, dict)):
            result[key] = item
    return result


def _number(value: Any) -> float:
    try:
        result = float(value)
        return result if math.isfinite(result) else 0.0
    except (TypeError, ValueError):
        return 0.0


def _bounded(value: Any) -> float:
    return min(1.0, max(0.0, _number(value)))


def _integer(value: Any) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return 1


def _distance_xy(a: Iterable[float], b: Iterable[float]) -> float:
    aa, bb = list(a), list(b)
    return math.hypot(aa[0] - bb[0], aa[1] - bb[1])


def _atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)
