"""Grounded strategy selection and strict JSON LLM planning boundary."""

from __future__ import annotations

import json
import logging
import math
import re
import time
import base64
import io
from typing import Any, Callable, Mapping, Protocol

import numpy as np
from PIL import Image
from .skills import default_skills

from .map_memory import MapView
from .motion import yaw_from_quaternion_xyzw
from psn_uav.model_client import ModelRequestError
from .navigation_map import render_navigation_map


class Planner(Protocol):
    def choose(self, task: str, view: MapView) -> dict[str, Any]: ...


class HeuristicPlanner:
    """Deterministic fallback for smoke tests and no-LLM operation."""

    def choose(self, task: str, view: MapView) -> dict[str, Any]:
        if not view.scan_complete:
            return {"skill": "initial_scan", "target_id": None, "region_id": None,
                    "reason": "perform the initial multi-view scan"}
        candidates = [c for c in view.target_candidates
                      if c["confirmation_attempts"] < c.get("confirmation_limit", 2)
                      and c.get("confirmation_ready", True)]
        if candidates:
            candidate = candidates[0]
            return {"skill": "confirm_target", "target_id": candidate["node_id"],
                    "region_id": None, "reason": "highest-ranked observed target candidate"}
        eligible = [r for r in view.regions
                    if r.get("distance_eligible", True)
                    and not r.get("blocked", False)]
        if eligible:
            region = min(eligible, key=lambda r: (
                r["visit_count"], -_region_utility(r), r["distance_m"], r["region_id"]))
            if _region_utility(region) >= 0.15:
                return {"skill": "explore_region", "target_id": None,
                        "region_id": region["region_id"], "reason": "best remaining grounded region"}
        return {"skill": "return_or_finish", "target_id": None, "region_id": None,
                "reason": "no sufficiently useful observed region remains"}


class _PlannerResponse:
    @staticmethod
    def _preview(value: Any, limit: int = 600) -> str:
        text = value if isinstance(value, str) else repr(value)
        text = re.sub(r"sk-[A-Za-z0-9_-]{12,}", "[REDACTED]", text)
        return text[:limit]

    def _fail(self, message: str, *, raw: Any = None, **details: Any) -> None:
        self.last_diagnostics = {
            "stage": "validation",
            "message": message,
            "raw_preview": self._preview(raw) if raw is not None else None,
            **details,
        }
        raise ValueError(message)

    @staticmethod
    def _parse_result(raw: Any) -> Any:
        text = raw.strip() if isinstance(raw, str) else raw
        if isinstance(text, str) and text.startswith("```"):
            text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.IGNORECASE)
        return json.loads(text) if isinstance(text, str) else dict(text)


class JsonLLMPlanner(_PlannerResponse):
    """Ask an injected LLM client to select only existing map IDs and skills."""

    ALLOWED = {"initial_scan", "confirm_target", "explore_region", "reobserve_scan",
               "return_or_finish", "inspect_global_graph"}

    def __init__(self, request: Callable[[Mapping[str, Any]], str], *,
                 graph_cooldown_actions: int = 6,
                 allow_global_graph: bool = True,
                 egocentric_graph: bool = False, layered_grid=None):
        if graph_cooldown_actions < 0:
            raise ValueError("graph_cooldown_actions must be non-negative")
        self.request = request
        self.allow_global_graph = bool(allow_global_graph)
        self.egocentric_graph = egocentric_graph
        self.layered_grid = layered_grid
        self.last_diagnostics: dict[str, Any] = {}
        self.observation: Mapping[str, Any] | None = None
        # ``inspect_global_graph`` is an explicit, auditable tool skill.  The
        # first planner call emits that skill; the following call receives the
        # full graph and must choose a navigation skill.
        self._graph_request_pending = False
        self.graph_cooldown_actions = int(graph_cooldown_actions)
        self._last_graph_action_count: int | None = None
        self._last_graph_signature: tuple[Any, ...] | None = None
        self.skill_catalog = [
            {"name": item.skill_id, "description": item.description,
             "action_sequence": item.action_sequence,
             "parameters": item.parameters}
            for item in default_skills()
        ]

    def set_observation(self, observation: Mapping[str, Any] | None) -> None:
        self.observation = observation

    @staticmethod
    def _image_payload(image: Any, *, depth: bool = False) -> dict[str, str] | None:
        try:
            array = np.asarray(image, dtype=np.float32) if depth else None
            if depth:
                if array.ndim == 3:
                    array = array[..., 0]
                valid = np.isfinite(array) & (array >= 0.2) & (array <= 20.0)
                scaled = np.clip((array - 0.2) / 19.8, 0.0, 1.0)
                stops = np.array([0, .25, .5, .75, 1], dtype=np.float32)
                colors = np.array([[35,35,180],[0,190,255],[30,210,80],
                                   [255,220,0],[220,30,20]], dtype=np.float32)
                pixels = np.stack([np.interp(scaled, stops, colors[:, c])
                                   for c in range(3)], axis=-1)
                pixels[~valid] = 0
                image = np.rint(pixels).astype(np.uint8)
            if not depth and isinstance(image, (bytes, bytearray)):
                img = Image.open(io.BytesIO(image)).convert("RGB")
            else:
                img = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
            img.thumbnail((512, 512))
            buffer = io.BytesIO()
            img.save(buffer, format="JPEG", quality=78)
            return {"encoding": "base64", "mime_type": "image/jpeg",
                    "data": base64.b64encode(buffer.getvalue()).decode("ascii")}
        except (TypeError, ValueError, OSError):
            return None

    @staticmethod
    def _compact_map(view: MapView) -> dict[str, Any]:
        """Keep decision-relevant semantics while the image carries topology."""
        target_ids = {str(item["node_id"]) for item in view.target_candidates}
        objects = []
        for node in view.nodes:
            point = node.get("centroid") or []
            if len(point) < 3:
                continue
            objects.append({
                "id": str(node.get("node_id", "")),
                "label": str(node.get("label", "unknown")),
                "caption": str(node.get("caption", ""))[:120],
                "position_m": [round(float(v), 2) for v in point[:3]],
                "confidence": round(float(node.get("confidence", 0.0)), 3),
                "observations": int(node.get("observations", 0)),
                "target_candidate": str(node.get("node_id", "")) in target_ids,
            })
        objects.sort(key=lambda item: (not item["target_candidate"], item["id"]))
        return {
            "pose_m": [round(float(v), 2) for v in view.pose],
            "scan_complete": bool(view.scan_complete),
            "objects": objects[:24],
            "edges": [
                {key: edge.get(key) for key in ("source", "target", "relation", "distance_m")}
                for edge in view.edges[:40]
            ],
            "targets": [
                {key: item.get(key) for key in (
                    "node_id", "label", "distance_m", "confidence", "observations",
                    "semantic_overlap", "uncertainty_m", "confirmation_ready",
                )}
                for item in view.target_candidates
            ],
            "regions": [
                {key: item.get(key) for key in (
                    "region_id", "labels", "waypoint", "distance_m", "route_cost_m",
                    "map_quality", "navigation_kind", "navigation_reachable",
                    "frontier_unknown_neighbors", "node_ids", "visit_count",
                )}
                for item in view.regions[:12]
            ],
            "active_target_id": view.active_target_id,
            "active_region_id": view.active_region_id,
            "motion_feedback": view.motion_feedback,
        }

    @staticmethod
    def _relative_location(point, pose, yaw) -> dict[str, Any]:
        delta_x, delta_y, delta_down = (float(value) - origin for value, origin in zip(point, pose))
        forward = math.cos(yaw) * delta_x + math.sin(yaw) * delta_y
        right = -math.sin(yaw) * delta_x + math.cos(yaw) * delta_y
        horizontal = math.hypot(forward, right)
        return {
            "forward_m": round(forward, 2),
            "right_m": round(right, 2),
            "up_m": round(-delta_down, 2),
            "bearing_deg": round(math.degrees(math.atan2(right, forward)), 1) if horizontal > 1e-8 else None,
            "horizontal_distance_m": round(horizontal, 2),
            "distance_3d_m": round(math.hypot(horizontal, delta_down), 2),
        }

    @staticmethod
    def _compact_global_map(view: MapView, *, max_nodes: int = 40,
                            max_edges: int = 80, max_regions: int = 16,
                            yaw: float | None = None) -> dict[str, Any]:
        """Return a bounded graph summary for an explicit graph inspection.

        The executor keeps the complete ConceptGraph.  The LLM only needs a
        small, grounded directory of target candidates, nearby objects,
        reachable regions and the edges connecting those records.  In
        particular, do not forward node metadata or observation history: both
        can grow with every camera update and are not needed for navigation
        skill selection.
        """
        target_ids = {str(item.get("node_id", "")) for item in view.target_candidates}

        def distance(node: Mapping[str, Any]) -> float:
            point = node.get("centroid") or []
            if len(point) < 2:
                return float("inf")
            try:
                return ((float(point[0]) - float(view.pose[0])) ** 2
                        + (float(point[1]) - float(view.pose[1])) ** 2) ** 0.5
            except (TypeError, ValueError):
                return float("inf")

        # Candidates always win the budget; the remainder is spatially local
        # context, which is what the navigation decision can act on next.
        raw_nodes = sorted(
            (node for node in view.nodes if isinstance(node, Mapping)),
            key=lambda node: (str(node.get("node_id", "")) not in target_ids,
                              distance(node), str(node.get("node_id", ""))),
        )
        selected_nodes = raw_nodes[:max_nodes]
        selected_ids = {str(node.get("node_id", "")) for node in selected_nodes}

        objects = []
        for node in selected_nodes:
            point = node.get("centroid") or []
            if len(point) < 3:
                continue
            objects.append({
                "id": str(node.get("node_id", "")),
                "label": str(node.get("label", "unknown"))[:80],
                "caption": str(node.get("caption", ""))[:80],
                **({"position_m": [round(float(value), 2) for value in point[:3]]} if yaw is None else
                   {"relative_location": JsonLLMPlanner._relative_location(point[:3], view.pose, yaw)}),
                "confidence": round(float(node.get("confidence", 0.0)), 3),
                "observations": int(node.get("observations", 0)),
                "target_candidate": str(node.get("node_id", "")) in target_ids,
            })

        regions = []
        for region in view.regions[:max_regions]:
            if not isinstance(region, Mapping):
                continue
            record = {
                key: region.get(key)
                for key in ("region_id", "labels", "waypoint", "distance_m",
                            "route_cost_m", "map_quality", "navigation_kind",
                            "navigation_reachable", "frontier_unknown_neighbors",
                            "visit_count")
                if region.get(key) is not None
            }
            record["labels"] = [str(label)[:40] for label in record.get("labels", [])[:6]]
            record["node_ids"] = [str(node_id) for node_id in region.get("node_ids", [])[:12]]
            if yaw is not None and "waypoint" in record:
                waypoint = record.pop("waypoint")
                if len(waypoint) >= 3:
                    record["relative_location"] = JsonLLMPlanner._relative_location(waypoint[:3], view.pose, yaw)
            regions.append(record)

        edges = []
        for edge in view.edges:
            if not isinstance(edge, Mapping):
                continue
            source, target = str(edge.get("source", "")), str(edge.get("target", ""))
            if source not in selected_ids or target not in selected_ids:
                continue
            edges.append({
                "source": source,
                "target": target,
                "relation": str(edge.get("relation", "near"))[:40],
                "distance_m": edge.get("distance_m"),
            })
            if len(edges) >= max_edges:
                break

        return {
            **({"pose_m": [round(float(value), 2) for value in view.pose]} if yaw is None else {
                "spatial_frame": {
                    "origin": "current UAV position",
                    "axes": "forward and right are horizontal relative to current heading; up is vertical",
                    "bearing_convention": "degrees from heading, positive right, negative left; null directly above or below",
                    "navigation_map_frame": "separate top-down image in world X/Y",
                },
            }),
            "map_step": int(view.map_step),
            "scan_complete": bool(view.scan_complete),
            "active_target_id": view.active_target_id,
            "active_region_id": view.active_region_id,
            "objects": objects,
            "targets": [
                {key: item.get(key) for key in (
                    "node_id", "label", "distance_m", "confidence", "observations",
                    "semantic_overlap", "uncertainty_m", "confirmation_ready",
                )}
                for item in view.target_candidates
            ],
            "regions": regions,
            "edges": edges,
            "graph_stats": {
                "total_nodes": len(view.nodes),
                "total_edges": len(view.edges),
                "returned_nodes": len(objects),
                "returned_edges": len(edges),
                "omitted_nodes": max(0, len(view.nodes) - len(objects)),
            },
            "motion_feedback": {
                key: view.motion_feedback.get(key)
                for key in ("turn_streak", "translation_m", "collision_count",
                            "last_skill_outcome")
                if key in view.motion_feedback
            },
        }

    @staticmethod
    def _graph_signature(view: MapView) -> tuple[Any, ...]:
        """Identify whether graph-relevant navigation context has changed."""
        node_ids = tuple(sorted(str(node.get("node_id", "")) for node in view.nodes))
        region_ids = tuple(sorted(
            (str(region.get("region_id", "")), int(region.get("visit_count", 0)))
            for region in view.regions
        ))
        target_ids = tuple(sorted(str(item.get("node_id", ""))
                                  for item in view.target_candidates))
        return (node_ids, region_ids, target_ids,
                str(view.active_target_id), str(view.active_region_id))

    def _graph_availability(self, view: MapView) -> tuple[bool, str]:
        """Allow graph inspection only after progress or a changed graph state."""
        if self._last_graph_action_count is None:
            return True, "first graph inspection"
        action_count = int(view.motion_feedback.get("action_count", 0) or 0)
        elapsed_actions = max(0, action_count - self._last_graph_action_count)
        if elapsed_actions < self.graph_cooldown_actions:
            return False, f"cooldown: {elapsed_actions}/{self.graph_cooldown_actions} actions"
        if self._graph_signature(view) == self._last_graph_signature:
            return False, "graph context unchanged since the previous inspection"
        return True, "graph context changed after the action cooldown"

    def choose(self, task: str, view: MapView) -> dict[str, Any]:
        previous_validation = self.last_diagnostics.get("message")
        self.last_diagnostics = {}
        evidence_aware = bool((self.observation or {}).get("evidence_aware_navigation"))
        target_options = view.target_candidates
        if evidence_aware:
            from .target_evidence import diverse_candidates
            target_options = diverse_candidates(
                [item for item in target_options
                 if item["confirmation_attempts"] < item.get("confirmation_limit", 2)
                 and item.get("confirmation_ready", True)], view.pose,
                self.observation.get("candidate_evidence", {}), limit=16)
        allowed_targets = [
            {"id": item["node_id"], "label": item["label"],
             "distance_m": item["distance_m"],
             "confidence": item.get("confidence"),
             "vertical_gap_m": item.get("vertical_gap_m"),
             "semantic_overlap": item["semantic_overlap"]}
            for item in target_options
            if item["confirmation_attempts"] < item.get("confirmation_limit", 2)
            and item.get("confirmation_ready", True)
        ]
        allowed_regions = [
            {"id": item["region_id"], "labels": item["labels"],
             "distance_m": item["distance_m"],
             "map_quality": item["map_quality"],
             "waypoint": item.get("waypoint"),
             "route_cost_m": item.get("route_cost_m"),
             "navigation_kind": item.get("navigation_kind"),
             **({"first_step_direction": item["first_step_direction"], "first_step_m": item["first_step_m"]}
                if "first_step_direction" in item else {}),
             "semantic_goal_kind": item.get("semantic_goal_kind"),
             "semantic_priority": item.get("semantic_priority", 0),
             "frontier_unknown_neighbors": item.get("frontier_unknown_neighbors", 0)}
            for item in view.regions
            if item.get("distance_eligible", True) and not item.get("blocked", False)
        ]
        target_limit = 16 if evidence_aware else 8
        allowed_targets = allowed_targets[:target_limit]
        if evidence_aware:
            by_id = {item["node_id"]: item for item in target_options}
            for item in allowed_targets:
                candidate = by_id[item["id"]]
                item.update(uncertainty_m=candidate.get("uncertainty_m"),
                            last_seen_age_actions=candidate.get("last_seen_age_actions"),
                            vertical_extent_m=candidate.get("vertical_extent_m"),
                            observations=candidate.get("observations"))
        allowed_regions = allowed_regions[:12]
        graph_followup = self._graph_request_pending
        graph_allowed, graph_reason = self._graph_availability(view)
        if not self.allow_global_graph:
            graph_allowed = False
            graph_reason = "disabled by the no-graph-memory ablation"
        if graph_followup:
            graph_allowed = False
            graph_reason = "follow-up request is already pending"
        allowed = set(self.ALLOWED)
        if view.scan_complete:
            allowed.discard("initial_scan")
        if not graph_allowed:
            allowed.discard("inspect_global_graph")
        allowed_skills = sorted(allowed)
        payload = {
            "kind": "conceptgraph_psn_uav_decision",
            "task": task,
            "allowed_skills": allowed_skills,
            "skills": [item for item in self.skill_catalog if item["name"] in allowed],
            "allowed_target_ids": [item["id"] for item in allowed_targets],
            "allowed_region_ids": [item["id"] for item in allowed_regions],
            # A bounded local option directory is enough to interpret IDs.
            # It contains neither the object inventory nor graph edges/history.
            "navigation_options": {
                "targets": allowed_targets,
                "regions": [{key: value for key, value in item.items() if key != "waypoint"}
                            for item in allowed_regions[:12]],
            },
            "motion_feedback": view.motion_feedback,
            "graph_inspection": {
                "available": graph_allowed,
                "reason": graph_reason,
                "minimum_actions_between_requests": self.graph_cooldown_actions,
            },
            "policy": (
                "Choose one predefined skill by name using the current RGB and metric-depth images. "
                "Never return primitive actions; the executor runs the skill action_sequence "
                "with safety checks. "
                "target_id and region_id must be copied from supplied allowed IDs. "
                "Never invent coordinates or objects. Prefer target confirmation when evidence "
                "is promising; otherwise prefer a reachable frontier with high unknown-boundary "
                "coverage when the target is not observed, or a reachable semantic region with "
                "useful task context. Region waypoints have passed the current local connectivity "
                "check. Inspect navigation_options: candidate_approach regions gather "
                "more target evidence without claiming confirmation. Prefer grounded semantic "
                "target leads to unrelated movement. Initial scan cannot repeat after bootstrap. "
                "Use reobserve_scan "
                "only when no executable target or region remains. Return JSON only: "
                '{"skill":"...","target_id":null,"region_id":null,"reason":"..."}. '
                + ("The skills list includes inspect_global_graph. Return it exactly when "
                   "the compact view is insufficient and you need the global map; "
                   "the planner will attach that tool result and ask for one final "
                   "navigation skill. Do not invent a graph skill name."
                   if graph_allowed else
                   "Global graph inspection is temporarily unavailable because "
                   f"{graph_reason}. Choose an available navigation skill and do not "
                   "return inspect_global_graph.")
            ),
        }
        if self.observation is not None:
            if self.observation.get("llm_direction_navigation"):
                payload["policy"] += (
                    " For exploration choose one checked body-relative direction using the live camera views. "
                    "Follow visible target clues even without a localized target; otherwise favor a new viewpoint "
                    "over recently visited space. Only confirm a current, visually plausible target from the shortlist."
                )
            if self.observation.get("first_step_navigation"):
                payload["policy"] = payload["policy"].replace(
                    "Region waypoints have passed the current local connectivity check.",
                    "Only the indicated body-relative first step has been checked. The rest of a route may be unknown. "
                    "When no target is observed, rank these directions using the camera views, task clues and unexplored area.")
            if self.observation.get("success_first_navigation"):
                payload["navigation_objective"] = {"priority": "task_success_then_exploration_efficiency", "collision_rate_limit": .40}
                payload["policy"] = payload["policy"].replace(
                    "Region waypoints have passed the current local connectivity check.",
                    "Region waypoints are observed semantic leads or depth-supported exploration hypotheses, not certified complete routes.")
                payload["policy"] += (
                    " Navigation success and active exploration have priority; the evaluation permits at most 40% collision episodes. "
                    "Prefer useful displacement and new viewpoints to repeated scans or premature finishing. "
                    "A real UpCamera and DownCamera support measured height changes. Use observed target instances, never evaluator coordinates. "
                    "The executor rechecks every short move; unknown map cells alone do not make a lead ineligible."
                )
            rgb = self.observation.get("rgb") or []
            depth = self.observation.get("depth") or []
            camera_limit = 5 if evidence_aware else 4
            payload["camera_order"] = ["front", "left", "right", "down", "up"][:min(camera_limit, max(len(rgb), len(depth)))]
            payload["current_rgb"] = [self._image_payload(item) for item in rgb[:camera_limit]]
            payload["current_depth_pseudocolor"] = [
                self._image_payload(item, depth=True) for item in depth[:camera_limit]
            ]
            # A public target reference is appearance evidence only. It is
            # intentionally kept separate from current views so the model
            # cannot mistake it for a live camera observation or route hint.
            target_reference = self.observation.get("target_image_reference")
            if isinstance(target_reference, Mapping) and target_reference.get("encoding") == "base64":
                payload["target_reference_image"] = target_reference
                payload["policy"] += (
                    " target_reference_image is an offline appearance reference for the described object; "
                    "compare it with candidate crops, but never infer its location or route from it."
                )
            evidence = self.observation.get("candidate_evidence", {})
            payload["candidate_visual_evidence"] = [
                {"target_id": item["id"], **evidence[item["id"]]}
                for item in allowed_targets if item["id"] in evidence
            ][:target_limit]
            payload["policy"] += (
                " Candidate crops explicitly identify the corresponding target IDs. "
                "Compare the task's visible attributes and relations, not category or "
                "distance alone. Repeated detections do not prove a task-instance match."
            )
            if evidence_aware:
                payload["policy"] += (
                    " Compare ALL candidate crops and their context images against distinctive task attributes "
                    "(flower color, object parts, arrangement and relations) before choosing an instance. "
                    "Small vertical gap and high detector confidence are not semantic evidence. A correct "
                    "candidate at a different height is preferable to a same-category distractor at your height. "
                    "Crops marked current_view=false are recent historical views with explicit age, not current visibility. "
                    "Several identical props may fit a generic description; do not claim unique identity from class alone. "
                    "Use the up and down views for high/low targets. If none matches, explore for new task evidence."
                )
        else:
            # Preserve the offline graph-planning API for callers without a
            # simulator observation. Online calls intentionally omit this.
            payload["map"] = self._compact_map(view)
            payload["navigation_map"] = render_navigation_map(view)
        # Global map inspection is an explicit skill invocation. The map summary
        # is sent on the next planner turn, so the executor can record the
        # inspection as a real skill instead of hiding it inside one request.
        if graph_followup:
            yaw = None
            if self.egocentric_graph:
                state = (self.observation or {}).get("state") or {}
                try:
                    yaw = yaw_from_quaternion_xyzw(state.get("orientation", state.get("quaternionr", [])))
                except (TypeError, ValueError):
                    pass
                self.last_diagnostics["graph_spatial_frame"] = (
                    "uav_heading" if yaw is not None else "world_missing_heading")
            payload["map"] = self._compact_global_map(view, yaw=yaw)
            if self.layered_grid is None:
                payload["navigation_map"] = render_navigation_map(view)
            else:
                grid_image, table, audit = self.layered_grid.render(
                    view, allowed_targets, allowed_regions, payload["map"]["objects"])
                payload["navigation_map"] = grid_image
                payload["grid_legend"] = table
                self.last_diagnostics["grid_view"] = audit
            payload["tool_result"] = (
                "The current global ConceptGraph is attached. Choose one allowed "
                "navigation skill now."
            )
            if yaw is not None:
                payload["tool_result"] += (
                    " Read objects and region waypoints in the UAV-relative frame described in spatial_frame."
                    " A bearing or a near edge describes geometry only. Use the allowed IDs and the checked"
                    " navigation options when selecting a skill."
                )
            if self.layered_grid is not None:
                payload["tool_result"] += (
                    " Read the height slices and grid_legend together. The teal area connects to the UAV"
                    " in the current slice. A second slice shows observations at another height;"
                    " vertical clearance requires independent depth checks. L markers are observed landmarks."
                    " Copy a full ID from the allowed list."
                )
        if previous_validation:
            payload["previous_validation_error"] = previous_validation
        raw = self.request(payload)
        self.last_diagnostics["target_reference_attached"] = bool(payload.get("target_reference_image"))
        if evidence_aware:
            self.last_diagnostics["target_shortlist"] = allowed_targets
            self.last_diagnostics["camera_order"] = payload.get("camera_order", [])
            self.last_diagnostics["candidate_crop_ids"] = [item["target_id"] for item in payload.get("candidate_visual_evidence", [])]
        try:
            parsed = self._parse_result(raw)
            if (not graph_followup and graph_allowed and isinstance(parsed, dict)
                    and parsed.get("skill") == "inspect_global_graph"):
                self.last_diagnostics["global_graph_requested"] = True
                self._graph_request_pending = True
                self._last_graph_action_count = int(view.motion_feedback.get("action_count", 0) or 0)
                self._last_graph_signature = self._graph_signature(view)
                return {"skill": "inspect_global_graph", "target_id": None,
                        "region_id": None,
                        "reason": str(parsed.get("reason", "request the current global graph"))[:500]}
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
        try:
            result = self._parse_result(raw)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self._fail("planner must return a JSON object", raw=raw,
                       exception_type=type(exc).__name__)
        if not isinstance(result, dict):
            self._fail("planner returned an unsupported decision", raw=raw)
        if (not isinstance(result.get("skill"), str)
                or result["skill"] not in (allowed - {"inspect_global_graph"})):
            self._fail("planner returned an unsupported skill", raw=raw,
                       returned_skill=result.get("skill") if isinstance(result, dict) else None)
        target_ids = set(payload["allowed_target_ids"])
        region_ids = set(payload["allowed_region_ids"])
        target_id, region_id = result.get("target_id"), result.get("region_id")
        if result["skill"] == "confirm_target" and (not isinstance(target_id, str) or target_id not in target_ids):
            self._fail("planner selected a target that is not in the observed candidate set",
                       raw=raw, returned_target_id=target_id,
                       allowed_target_ids=sorted(target_ids))
        if result["skill"] == "explore_region" and (not isinstance(region_id, str) or region_id not in region_ids):
            self._fail("planner selected a region that is not in the map",
                       raw=raw, returned_region_id=region_id,
                       allowed_region_ids=sorted(region_ids))
        if result["skill"] != "confirm_target":
            target_id = None
        if result["skill"] != "explore_region":
            region_id = None
        if graph_followup:
            self._graph_request_pending = False
        return {"skill": result["skill"], "target_id": target_id, "region_id": region_id,
                "reason": str(result.get("reason", ""))[:500]}


class SceneGraphTargetPlanner(_PlannerResponse):
    """Select a grounded scene-graph target; navigation stays local.

    This is the planner used by the simulator path.  It follows the original
    ConceptGraphs division of labor: the language model ranks meaningful
    objects, while the agent and motion layer choose scans, routes, and safe
    motion.  The response is converted to the legacy agent decision shape so
    the execution and audit code do not need to know about the transport
    boundary.
    """

    def __init__(self, request: Callable[[Mapping[str, Any]], str], *, max_objects: int = 24):
        if max_objects <= 0:
            raise ValueError("max_objects must be positive")
        self.request = request
        self.max_objects = int(max_objects)
        self.target_selection_only = True
        self.last_diagnostics: dict[str, Any] = {}

    def _object_directory(self, view: MapView) -> list[dict[str, Any]]:
        """Return paper-style object records, without edges or motion state."""
        candidate_ids = {str(item["node_id"]) for item in view.target_candidates}
        nodes = []
        for node in view.nodes:
            point = node.get("centroid") or []
            if len(point) < 3:
                continue
            nodes.append({
                "id": str(node.get("node_id", "")),
                "tag": str(node.get("label", "unknown"))[:80],
                "caption": str(node.get("caption", ""))[:160],
                "position_m": [round(float(v), 2) for v in point[:3]],
                "confidence": round(float(node.get("confidence", 0.0)), 3),
                "observations": int(node.get("observations", 0)),
                "target_candidate": str(node.get("node_id", "")) in candidate_ids,
            })
        # Candidates are most useful to the selector; nearby context objects
        # preserve the scene-graph semantics without sending the whole graph.
        nodes.sort(key=lambda item: (
            not item["target_candidate"],
            item["id"],
        ))
        return nodes[:self.max_objects]

    def choose(self, task: str, view: MapView) -> dict[str, Any]:
        candidates = [
            {
                "id": item["node_id"],
                "tag": str(item.get("label", "unknown"))[:80],
                "distance_m": round(float(item.get("distance_m", 0.0)), 2),
                "confidence": round(float(item.get("confidence", 0.0)), 3),
                "observations": int(item.get("observations", 0)),
                "semantic_overlap": round(float(item.get("semantic_overlap", 0.0)), 3),
            }
            for item in view.target_candidates
            if item.get("confirmation_attempts", 0) < 2
            and item.get("confirmation_ready", True)
        ]
        if not candidates:
            regions = [
                {"id": str(item["region_id"]),
                 "labels": [str(label)[:80] for label in item.get("labels", [])[:8]],
                 "distance_m": round(float(item.get("distance_m", 0.0)), 2),
                 "map_quality": round(float(item.get("map_quality", 0.0)), 3),
                 "navigation_kind": str(item.get("navigation_kind", "semantic_region")),
                 "frontier_unknown_neighbors": int(item.get("frontier_unknown_neighbors", 0))}
                for item in view.regions
                if item.get("distance_eligible", True) and not item.get("blocked", False)
            ][:12]
            if not regions:
                self._fail("no grounded target or reachable region is available")
            payload = {
                "kind": "conceptgraph_exploration_selection",
                "task": task,
                "reachable_regions": regions,
                "allowed_region_ids": [item["id"] for item in regions],
                "policy": (
                    "No target is currently grounded. Choose the most useful reachable "
                    "region for making progress toward the task and gathering new evidence. "
                    "Select only a supplied region id; do not invent coordinates or objects. "
                    'Return JSON only: {"region_id":"...","reason":"..."}'
                ),
            }
            self.last_diagnostics = {}
            raw = self.request(payload)
            try:
                result = self._parse_result(raw)
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                self._fail("exploration selector must return a JSON object", raw=raw,
                           exception_type=type(exc).__name__)
            region_id = result.get("region_id") if isinstance(result, dict) else None
            if not isinstance(region_id, str) or region_id not in {item["id"] for item in regions}:
                self._fail("exploration selector returned an unavailable region", raw=raw,
                           returned_region_id=region_id,
                           allowed_region_ids=[item["id"] for item in regions])
            return {"skill": "explore_region", "target_id": None,
                    "region_id": region_id,
                    "reason": str(result.get("reason", "selected reachable exploration region"))[:500]}
        payload = {
            "kind": "conceptgraph_target_selection",
            "task": task,
            "scene_objects": self._object_directory(view),
            "candidate_targets": candidates,
            "allowed_target_ids": [item["id"] for item in candidates],
            "policy": (
                "Select the most useful observed object for the task. Prefer semantic "
                "match, confidence, repeated observations, and a reachable distance. "
                "Return only an existing allowed target id; do not provide coordinates, "
                "movement, scan instructions, or a finish decision. Return JSON only: "
                '{"target_id":"...","reason":"..."}'
            ),
        }
        self.last_diagnostics = {}
        raw = self.request(payload)
        try:
            result = self._parse_result(raw)
        except (json.JSONDecodeError, TypeError, ValueError) as exc:
            self._fail("target selector must return a JSON object", raw=raw,
                       exception_type=type(exc).__name__)
        target_id = result.get("target_id") if isinstance(result, dict) else None
        if not isinstance(target_id, str) or target_id not in {item["id"] for item in candidates}:
            self._fail("target selector returned an ungrounded target", raw=raw,
                       returned_target_id=target_id,
                       allowed_target_ids=[item["id"] for item in candidates])
        return {
            "skill": "confirm_target",
            "target_id": target_id,
            "region_id": None,
            "reason": str(result.get("reason", "selected grounded scene-graph target"))[:500],
        }


class RetryingPlanner:
    """Wait for a valid LLM decision without executing a heuristic substitute.

    Retries do not consume simulator actions. KeyboardInterrupt/SystemExit
    propagate so an operator can cancel an unavailable provider.
    """

    def __init__(self, primary: Planner, *, retry_backoff_s: float = 1.5,
                 max_attempts: int = 8):
        if max_attempts <= 0:
            raise ValueError("max_attempts must be positive")
        self.primary = primary
        self.retry_backoff_s = retry_backoff_s
        self.max_attempts = int(max_attempts)
        self.last_diagnostics: dict[str, Any] = {}

    def choose(self, task: str, view: MapView) -> dict[str, Any]:
        failures = []
        attempt = 0
        while True:
            attempt += 1
            try:
                result = self.primary.choose(task, view)
                self.last_diagnostics = {
                    "fallback": False, "decision_source": "llm",
                    "planner_attempts": attempt, "validation_failures": failures[-20:],
                    "request": dict(getattr(getattr(self.primary, "request", None),
                                            "last_diagnostics", {}) or {}),
                }
                for key in ("target_shortlist", "camera_order", "candidate_crop_ids", "target_reference_attached",
                            "graph_spatial_frame", "grid_view"):
                    if key in getattr(self.primary, "last_diagnostics", {}):
                        self.last_diagnostics[key] = self.primary.last_diagnostics[key]
                return result
            except ModelRequestError:
                # HTTP retries belong to the transport. This also prevents
                # multiplying a permanent subscription error by planner retries.
                raise
            except (ValueError, RuntimeError) as exc:
                diagnostic = dict(getattr(self.primary, "last_diagnostics", {}) or {})
                # HTTP client errors are already redacted before being raised.
                message = JsonLLMPlanner._preview(str(exc))
                failures.append({"attempt": attempt, "message": message, **diagnostic})
                failures = failures[-20:]
                self.last_diagnostics = {"fallback": False, "waiting_for_llm": True,
                                         "planner_attempts": attempt, "failures": failures}
                if attempt >= self.max_attempts:
                    raise RuntimeError(
                        f"LLM decision failed after {attempt} attempts; "
                        "stopping without fallback"
                    ) from exc
                logging.getLogger(__name__).warning(
                    "LLM decision attempt %d invalid; retrying without motion or fallback: %s",
                    attempt, message)
                time.sleep(min(30.0, self.retry_backoff_s * (2 ** min(attempt - 1, 5))))


class FallbackPlanner:
    """Keep an invalid/unavailable LLM response from aborting an episode."""

    def __init__(self, primary: Planner, fallback: Planner):
        self.primary, self.fallback = primary, fallback
        self.last_fallback_reason: str | None = None
        self.last_diagnostics: dict[str, Any] = {}

    def choose(self, task: str, view: MapView) -> dict[str, Any]:
        try:
            result = self.primary.choose(task, view)
            self.last_fallback_reason = None
            self.last_diagnostics = {}
            return result
        except Exception as exc:
            self.last_fallback_reason = type(exc).__name__
            primary_diagnostics = dict(getattr(self.primary, "last_diagnostics", {}) or {})
            self.last_diagnostics = {
                "fallback": True,
                "exception_type": type(exc).__name__,
                "exception_message": str(exc)[:500],
                **primary_diagnostics,
            }
            result = self.fallback.choose(task, view)
            result["reason"] = (
                f"deterministic fallback after {self.last_fallback_reason} "
                f"({str(exc)[:180]}): "
                f"{result.get('reason', '')}"
            )[:500]
            return result


def _region_utility(region: Mapping[str, Any]) -> float:
    quality = min(1.0, max(0.0, float(region.get("map_quality", 0.0))))
    visits = max(0, int(region.get("visit_count", 0)))
    distance = max(0.0, float(region.get("distance_m", 0.0)))
    novelty = 1.0 / (1.0 + visits)
    semantic_prior = min(0.35, 0.05 * len(region.get("labels", [])))
    return max(0.0, 0.55 * novelty + 0.35 * quality + semantic_prior - 0.004 * distance)
