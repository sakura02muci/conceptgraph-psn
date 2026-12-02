"""A conservative, depth-fused local free-space map for online UAV navigation.

Semantic object centroids describe occupied surfaces.  They must therefore not
be used directly as navigation commands.  This module keeps a separate 2-D
horizontal map of observed free rays and obstacle endpoints, then exposes only
free, connected observation poses to the controller.
"""
from __future__ import annotations

import heapq
import math
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEPTH_SATURATION_M = 65.0
GridCell = Tuple[int, int]


class LocalFreeSpaceMap:
    """Persistent world-aligned occupancy evidence at the current flight level."""

    def __init__(
        self,
        resolution_m: float = 0.5,
        max_range_m: float = 12.0,
        body_radius_m: float = 0.5,
        body_half_height_m: float = 0.45,
    ) -> None:
        self.resolution_m = float(resolution_m)
        self.max_range_m = float(max_range_m)
        self.body_radius_m = float(body_radius_m)
        self.body_half_height_m = float(body_half_height_m)
        self.body_radius_cells = max(1, int(math.ceil(body_radius_m / resolution_m)))
        self.free_hits: Dict[GridCell, int] = defaultdict(int)
        self.occupied_hits: Dict[GridCell, int] = defaultdict(int)
        self.recent_occupied_hits: Dict[GridCell, int] = defaultdict(int)
        self.visited: set[GridCell] = set()
        self.last_down_clearance_m: Optional[float] = None
        self.frames_integrated = 0
        self.last_camera_count = 0
        self.flight_level_m: Optional[float] = None

    def reset(self) -> None:
        self.free_hits.clear()
        self.occupied_hits.clear()
        self.recent_occupied_hits.clear()
        self.visited.clear()
        self.last_down_clearance_m = None
        self.frames_integrated = 0
        self.last_camera_count = 0
        self.flight_level_m = None

    def integrate(
        self,
        depth_images: Sequence[Optional[np.ndarray]],
        position: Sequence[float],
        yaw: float,
        camera_offsets_body: Optional[Sequence[Sequence[float]]] = None,
        *, preserve_layer: bool = False,
    ) -> None:
        """Fuse Front/Left/Right rays and Down-camera vertical clearance.

        Only the centre vertical band of horizontal cameras contributes to the
        horizontal map.  This avoids treating sky/ground pixels as free space
        at the drone's flight height.  Down-camera depth is used as vertical
        support evidence, not projected onto the horizontal obstacle layer.
        ``camera_offsets_body`` is optional for compatibility; when supplied,
        each horizontal ray starts at its camera's body-frame XY origin.
        """
        origin = np.asarray(position, dtype=np.float64)
        # Occupancy is a slice at flight height, not an infinitely tall wall.
        if not preserve_layer and self.flight_level_m is not None and abs(origin[2] - self.flight_level_m) > .2:
            self.reset()
        self.flight_level_m = float(origin[2])
        self.recent_occupied_hits.clear()
        origin_cell = self.world_to_cell(origin[:2])
        self.free_hits[origin_cell] += 1
        self.visited.add(origin_cell)
        self.last_camera_count = min(4, len(depth_images))
        offsets = (0.0, -math.pi / 2.0, math.pi / 2.0)
        for index, offset in enumerate(offsets):
            if index >= len(depth_images):
                continue
            camera_origin = origin
            if camera_offsets_body is not None and index < len(camera_offsets_body):
                body_offset = np.asarray(camera_offsets_body[index], dtype=np.float64)
                if body_offset.size >= 2 and np.all(np.isfinite(body_offset[:2])):
                    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
                    world_offset = np.asarray([
                        cos_yaw * body_offset[0] - sin_yaw * body_offset[1],
                        sin_yaw * body_offset[0] + cos_yaw * body_offset[1],
                        float(body_offset[2]) if body_offset.size >= 3 else 0.0,
                    ])
                    camera_origin = origin + world_offset
            self._integrate_horizontal(
                depth_images[index], camera_origin, yaw + offset, float(origin[2])
            )
        if len(depth_images) > 3:
            self._integrate_down(depth_images[3])
        self.frames_integrated += 1

    def world_to_cell(self, xy: Sequence[float]) -> GridCell:
        return (
            int(math.floor(float(xy[0]) / self.resolution_m)),
            int(math.floor(float(xy[1]) / self.resolution_m)),
        )

    def cell_to_world(self, cell: GridCell, z: float) -> np.ndarray:
        return np.asarray([
            (float(cell[0]) + 0.5) * self.resolution_m,
            (float(cell[1]) + 0.5) * self.resolution_m,
            float(z),
        ], dtype=np.float64)

    @staticmethod
    def _valid_depth(values: np.ndarray) -> np.ndarray:
        values = np.asarray(values, dtype=np.float32)
        return values[np.isfinite(values) & (values > 0.1) & (values < DEPTH_SATURATION_M)]

    def _integrate_down(self, depth: Optional[np.ndarray]) -> None:
        if depth is None or not isinstance(depth, np.ndarray) or depth.ndim != 2:
            self.last_down_clearance_m = None
            return
        height, width = depth.shape
        crop = depth[
            int(height * 0.30):int(height * 0.70),
            int(width * 0.30):int(width * 0.70),
        ]
        values = self._valid_depth(crop)
        self.last_down_clearance_m = (
            float(np.percentile(values, 15)) if values.size >= 32 else None
        )

    def _integrate_horizontal(
        self, depth: Optional[np.ndarray], origin: np.ndarray, camera_yaw: float,
        flight_level_m: Optional[float] = None,
    ) -> None:
        if depth is None or not isinstance(depth, np.ndarray) or depth.ndim != 2:
            return
        height, width = depth.shape
        focal = 0.5 * width / math.tan(math.radians(90.0) * 0.5)
        rows = range(max(0, int(height * 0.38)), min(height, int(height * 0.62)), 12)
        columns = range(0, width, 12)
        for row in rows:
            for col in columns:
                value = float(depth[row, col])
                if not math.isfinite(value) or value <= 0.1 or value >= DEPTH_SATURATION_M:
                    continue
                lateral = (float(col) - (width - 1) * 0.5) / focal
                vertical = (float(row) - (height - 1) * 0.5) / focal
                forward = value / math.sqrt(1.0 + lateral * lateral + vertical * vertical)
                horizontal_range = forward * math.sqrt(1.0 + lateral * lateral)
                camera_height = (float(origin[2]) - flight_level_m
                                 if flight_level_m is not None else 0.)
                surface_height = camera_height + forward * vertical
                in_slice = abs(surface_height) <= self.body_half_height_m
                # Rays aimed at ground/ceiling certify only the prefix still
                # inside the flight slab; their endpoints are not XY walls.
                slope = vertical / math.sqrt(1.0 + lateral * lateral)
                slab_range = float("inf")
                if abs(slope) > 1e-8:
                    boundary = self.body_half_height_m if slope > 0 else -self.body_half_height_m
                    slab_range = max(0., (boundary - camera_height) / slope)
                hit_surface = in_slice and horizontal_range <= self.max_range_m
                horizontal_range = min(self.max_range_m, horizontal_range, slab_range)
                if horizontal_range <= .05:
                    continue
                ray_yaw = camera_yaw + math.atan(lateral)
                endpoint = np.asarray([
                    origin[0] + math.cos(ray_yaw) * horizontal_range,
                    origin[1] + math.sin(ray_yaw) * horizontal_range,
                ], dtype=np.float64)
                start_cell = self.world_to_cell(origin[:2])
                end_cell = self.world_to_cell(endpoint)
                line = list(self._line_cells(start_cell, end_cell))
                # The measured surface is occupied only when it was observed
                # before the integration horizon. A clipped long ray ends in
                # unknown space, not an artificial wall.
                free_cells = line[:-1] if hit_surface else line
                for cell in free_cells:
                    self.free_hits[cell] += 1
                if hit_surface and line:
                    self.occupied_hits[line[-1]] += 1
                    self.recent_occupied_hits[line[-1]] += 1

    @staticmethod
    def _line_cells(start: GridCell, end: GridCell) -> Iterable[GridCell]:
        x0, y0 = start
        x1, y1 = end
        dx, dy = abs(x1 - x0), abs(y1 - y0)
        sx, sy = (1 if x0 < x1 else -1), (1 if y0 < y1 else -1)
        error = dx - dy
        while True:
            yield (x0, y0)
            if (x0, y0) == (x1, y1):
                return
            twice_error = 2 * error
            if twice_error > -dy:
                error -= dy
                x0 += sx
            if twice_error < dx:
                error += dx
                y0 += sy

    def _occupied(self, cell: GridCell) -> bool:
        # A single endpoint sample is noisy at depth discontinuities. Demand
        # corroboration unless it consistently contradicts free-ray evidence.
        occupied = self.occupied_hits.get(cell, 0)
        free = self.free_hits.get(cell, 0)
        # Fresh corroborated surfaces must not disappear behind accumulated
        # free rays from other viewpoints or mixed-depth boundary pixels.
        return (self.recent_occupied_hits.get(cell, 0) >= 2
                or (occupied >= 2 and occupied > free))

    def is_traversable(self, cell: GridCell) -> bool:
        if self.free_hits.get(cell, 0) <= 0 or self._occupied(cell):
            return False
        # Use the same body radius and obstacle-cell quantization as the
        # execution capsule, rather than the smaller cardinal-cell dilation.
        clearance = self.body_radius_m + self.resolution_m * math.sqrt(0.5)
        radius = int(math.ceil(clearance / self.resolution_m))
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if (math.hypot(dx, dy) * self.resolution_m <= clearance
                        and self._occupied((cell[0] + dx, cell[1] + dy))):
                    return False
        return True

    def _astar(self, start: GridCell, goal: GridCell, max_expansions: int = 1800,
               start_position: Optional[Sequence[float]] = None) -> Optional[List[GridCell]]:
        # The vehicle's current cell can touch an observed surface because of
        # depth quantisation. It is a valid graph origin; every subsequent
        # cell still obeys inflated-obstacle traversability.
        if not self.is_traversable(goal):
            return None
        open_set = [(0.0, 0.0, start)]
        previous: Dict[GridCell, GridCell] = {}
        cost = {start: 0.0}
        expansions = 0
        neighbors = tuple((dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1) if dx or dy)
        while open_set and expansions < max_expansions:
            _, current_cost, current = heapq.heappop(open_set)
            if current == goal:
                path = [current]
                while current in previous:
                    current = previous[current]
                    path.append(current)
                return list(reversed(path))
            if current_cost != cost.get(current):
                continue
            expansions += 1
            for dx, dy in neighbors:
                candidate = (current[0] + dx, current[1] + dy)
                if candidate != start and not self.is_traversable(candidate):
                    continue
                if current == start and start_position is not None:
                    point = self.cell_to_world(candidate, float(start_position[2]))
                    delta = point[:2] - np.asarray(start_position[:2], dtype=float)
                    if not self.forward_sweep_clear(
                        start_position, math.atan2(delta[1], delta[0]),
                        float(np.linalg.norm(delta)), self.body_radius_m,
                    ):
                        continue
                if dx and dy and (
                    not self.is_traversable((current[0] + dx, current[1]))
                    or not self.is_traversable((current[0], current[1] + dy))
                ):
                    continue
                step = math.hypot(dx, dy)
                new_cost = current_cost + step
                if new_cost >= cost.get(candidate, float("inf")):
                    continue
                cost[candidate] = new_cost
                previous[candidate] = current
                heuristic = math.hypot(candidate[0] - goal[0], candidate[1] - goal[1])
                heapq.heappush(open_set, (new_cost + heuristic, new_cost, candidate))
        return None

    def resolve_observation_pose(
        self,
        start: Sequence[float],
        desired: Sequence[float],
        max_snap_m: float = 3.0,
        max_path_m: float = 14.0,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Return a free pose near ``desired`` connected to ``start`` by A*."""
        resolved = self.resolve_observation_path(
            start, desired, max_snap_m=max_snap_m, max_path_m=max_path_m
        )
        if resolved is None:
            return None
        points, path_cost = resolved
        return points[-1], path_cost

    def resolve_observation_path(
        self,
        start: Sequence[float],
        desired: Sequence[float],
        max_snap_m: float = 3.0,
        max_path_m: float = 14.0,
    ) -> Optional[Tuple[List[np.ndarray], float]]:
        """Return free world poses along a connected path near ``desired``.

        The returned list excludes the current pose and contains grid-cell
        centres.  Consumers can use a short lookahead rather than steering in
        a straight line to a semantic object anchor.
        """
        start_cell = self.world_to_cell(start[:2])
        desired_xy = np.asarray(desired[:2], dtype=np.float64)
        candidates = []
        for cell in self.free_hits:
            if not self.is_traversable(cell):
                continue
            point = self.cell_to_world(cell, float(start[2]))
            offset = float(np.linalg.norm(point[:2] - desired_xy))
            if offset <= max_snap_m:
                candidates.append((offset, cell))
        for _, cell in sorted(candidates)[:48]:
            path = self._astar(start_cell, cell, start_position=start)
            if path is None:
                continue
            path_cost = (len(path) - 1) * self.resolution_m
            if path_cost <= max_path_m:
                points = [self.cell_to_world(item, float(start[2])) for item in path[1:]]
                if points:
                    return points, path_cost
        return None

    def advance_toward(
        self,
        start: Sequence[float],
        target: Sequence[float],
        max_progress_m: float = 6.0,
    ) -> Optional[Tuple[np.ndarray, float]]:
        """Return the furthest connected observed-free pose toward a semantic target."""
        resolved = self.advance_toward_path(start, target, max_progress_m=max_progress_m)
        if resolved is None:
            return None
        points, path_cost = resolved
        return points[-1], path_cost

    def advance_toward_path(
        self,
        start: Sequence[float],
        target: Sequence[float],
        max_progress_m: float = 6.0,
    ) -> Optional[Tuple[List[np.ndarray], float]]:
        """Return a connected route whose endpoint makes progress toward target."""
        start_xy = np.asarray(start[:2], dtype=np.float64)
        direction = np.asarray(target[:2], dtype=np.float64) - start_xy
        length = float(np.linalg.norm(direction))
        if length < 1e-3:
            return None
        direction /= length
        candidates = []
        for cell in self.free_hits:
            if not self.is_traversable(cell):
                continue
            point = self.cell_to_world(cell, float(start[2]))
            delta = point[:2] - start_xy
            distance = float(np.linalg.norm(delta))
            if not (self.resolution_m <= distance <= max_progress_m):
                continue
            progress = float(np.dot(delta, direction))
            if progress <= 0.0:
                continue
            lateral = abs(float(delta[0] * direction[1] - delta[1] * direction[0]))
            candidates.append((-(progress - 0.35 * lateral), cell))
        start_cell = self.world_to_cell(start_xy)
        for _, cell in sorted(candidates)[:48]:
            path = self._astar(start_cell, cell, start_position=start)
            if path is not None:
                points = [self.cell_to_world(item, float(start[2])) for item in path[1:]]
                if points:
                    return points, (len(path) - 1) * self.resolution_m
        return None

    def forward_sweep_clear(
        self,
        start: Sequence[float],
        yaw: float,
        travel_m: float = 1.0,
        clearance_m: float = 0.55,
    ) -> bool:
        """Require observed free cells, not merely the absence of obstacles."""
        return self.assess_forward_sweep(start, yaw, travel_m, clearance_m)["status"] == "clear"

    def assess_forward_sweep(
        self,
        start: Sequence[float],
        yaw: float,
        travel_m: float = 1.0,
        clearance_m: float = 0.55,
    ) -> dict:
        """Assess a horizontal grid capsule as blocked, unknown, or clear.

        Coverage is conservative at the map resolution and flight slice, not a
        proof of continuous 3-D visibility or collision/render consistency.
        """
        position = np.asarray(start, dtype=np.float64)
        parameters = np.asarray([yaw, travel_m, clearance_m, self.resolution_m], dtype=float)
        if (position.shape != (3,) or not np.isfinite(position).all()
                or not np.isfinite(parameters).all() or travel_m < 0
                or clearance_m <= 0 or self.resolution_m <= 0):
            raise ValueError("Sweep needs a finite 3-D start, yaw, nonnegative travel and positive dimensions")
        result = {"status": "blocked", "reason": "occupied_sweep", "required_cells": 0,
                  "observed_free_cells": 0, "unknown_cells": 0, "coverage_fraction": 0.0}
        if not self._forward_sweep_unblocked(position, yaw, travel_m, clearance_m):
            return result
        direction = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        start_xy = position[:2]
        end_xy = start_xy + direction * travel_m
        padding = self.resolution_m * math.sqrt(.5)
        radius = clearance_m + padding
        lower = np.floor((np.minimum(start_xy, end_xy) - radius) / self.resolution_m).astype(int)
        upper = np.floor((np.maximum(start_xy, end_xy) + radius) / self.resolution_m).astype(int)
        if int(upper[0] - lower[0] + 1) * int(upper[1] - lower[1] + 1) > 1_000_000:
            raise ValueError("Sweep exceeds the bounded local-map query area")
        unknown = 0
        required = 0
        free = 0
        for column in range(int(lower[0]), int(upper[0]) + 1):
            for row in range(int(lower[1]), int(upper[1]) + 1):
                cell = (column, row)
                point = self.cell_to_world(cell, float(position[2]))[:2]
                projection = float(np.clip(np.dot(point - start_xy, direction), 0., travel_m))
                distance = float(np.linalg.norm(point - (start_xy + direction * projection)))
                if distance > radius:
                    continue
                if self._occupied(cell):
                    continue
                required += 1
                if self.free_hits.get(cell, 0) > 0 and not self._occupied(cell):
                    free += 1
                else:
                    unknown += 1
        result.update(status="unknown" if unknown else "clear",
                      reason="unobserved_sweep" if unknown else "observed_free_sweep",
                      required_cells=required, observed_free_cells=free, unknown_cells=unknown,
                      coverage_fraction=free / required if required else 0.0)
        return result

    def _forward_sweep_unblocked(
        self,
        start: Sequence[float],
        yaw: float,
        travel_m: float,
        clearance_m: float,
    ) -> bool:
        start_xy = np.asarray(start[:2], dtype=np.float64)
        direction = np.asarray([math.cos(yaw), math.sin(yaw)], dtype=np.float64)
        end_xy = start_xy + direction * max(0.0, float(travel_m))
        segment = end_xy - start_xy
        segment_sq = float(np.dot(segment, segment))
        radius = max(0.0, float(clearance_m))
        for cell, hits in self.occupied_hits.items():
            if hits <= 0 or not self._occupied(cell):
                continue
            point = self.cell_to_world(cell, float(start[2]))[:2]
            if segment_sq <= 1e-9:
                distance = float(np.linalg.norm(point - start_xy))
            else:
                projection = float(np.dot(point - start_xy, segment) / segment_sq)
                projection = min(1.0, max(0.0, projection))
                closest = start_xy + projection * segment
                distance = float(np.linalg.norm(point - closest))
            if distance <= radius + self.resolution_m * math.sqrt(0.5):
                # The root can start inside only the cell-quantization padding
                # despite being outside the configured body radius. Permit a
                # strictly receding escape, not motion closer to that surface.
                start_distance = float(np.linalg.norm(point - start_xy))
                receding = float(np.dot(point - start_xy, segment)) < -1e-8
                if (start_distance > radius + 1e-6 and receding
                        and distance >= start_distance - 1e-6):
                    continue
                return False
        return True

    def summary(self, position: Sequence[float]) -> Dict[str, object]:
        return {
            "representation": "depth_fused_local_free_space",
            "resolution_m": self.resolution_m,
            "body_half_height_m": self.body_half_height_m,
            "flight_level_m": self.flight_level_m,
            "frames_integrated": self.frames_integrated,
            "free_cells": sum(1 for cell in self.free_hits if self.is_traversable(cell)),
            "occupied_cells": len(self.occupied_hits),
            "visited_cells": len(self.visited),
            "down_clearance_m": self.last_down_clearance_m,
            "camera_count": self.last_camera_count,
            "position_cell": list(self.world_to_cell(position[:2])),
        }
