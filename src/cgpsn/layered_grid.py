"""World-aligned depth slices presented during explicit global graph inspection."""

import base64
from collections import deque
import hashlib
from io import BytesIO
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw

from conceptgraphs_uav.free_space_map import LocalFreeSpaceMap


class LayeredGrid:
    height_m = 0.5

    def __init__(self, directory, **map_options):
        self.directory = Path(directory)
        self.options = map_options
        self.layers = {}
        self.yaw = None

    def level(self, z):
        return math.floor(z / self.height_m + .5)

    def integrate(self, images, pose, yaw, offsets):
        level = self.level(pose[2])
        if level not in self.layers:
            self.layers[level] = LocalFreeSpaceMap(**self.options)
        self.layers[level].integrate(images, pose, yaw, offsets, preserve_layer=True)
        self.yaw = yaw

    @staticmethod
    def _distances(layer, start):
        """Cardinal connected distances through observed cells with body clearance."""
        if layer is None or start not in layer.free_hits:
            return {}
        queue = deque([start])
        distances = {start: 0.}
        while queue:
            x, y = queue.popleft()
            for neighbor in ((x+1, y), (x-1, y), (x, y+1), (x, y-1)):
                if neighbor not in distances and layer.is_traversable(neighbor):
                    distances[neighbor] = distances[x, y] + layer.resolution_m
                    queue.append(neighbor)
        return distances

    def render(self, view, allowed_targets, allowed_regions, objects):
        level = self.level(view.pose[2])
        geometry = self.layers.get(level)
        if geometry is None:
            geometry = LocalFreeSpaceMap(**self.options)
        start = geometry.world_to_cell(view.pose)
        distances = self._distances(geometry, start)
        nodes = {n["node_id"]: n for n in view.nodes}
        regions = {r["region_id"]: r for r in view.regions}
        markers = []
        levels = [level]
        target_ids = {item["id"] for item in allowed_targets}
        landmarks = [item for item in objects if item["id"] not in target_ids][:8]
        for kind, options in (("T", allowed_targets), ("R", allowed_regions), ("L", landmarks)):
            for i, option in enumerate(options, 1):
                key = option["id"]
                item = nodes.get(key, {}) if kind != "R" else regions.get(key, {})
                point = item.get("centroid" if kind != "R" else "waypoint")
                if point is None or len(point) < 3:
                    continue
                cell = geometry.world_to_cell(point)
                other = self.level(point[2])
                record = dict(symbol=f"{kind}{i}", id=key, cell=list(cell), level=other,
                              up_from_uav_m=round(view.pose[2]-point[2], 2))
                if kind != "R":
                    record["label"] = item.get("label")
                    record["last_seen_action"] = item.get("last_seen_step", item.get("metadata", {}).get("step"))
                    if other != level and len(levels) == 1 and (kind == "T" or option.get("target_candidate")):
                        levels.append(other)
                else:
                    record["connected_path_m"] = distances.get(cell) if other == level else None
                markers.append(record)

        evidence = {k: self.layers[k] for k in levels if k in self.layers}
        cells = [start] + [tuple(m["cell"]) for m in markers if m["level"] in levels]
        for layer in evidence.values():
            cells.extend(layer.free_hits)
            cells.extend(layer.occupied_hits)
        xs, ys = zip(*cells)
        side = 448
        scale = min(18., (side-36) / max(max(xs)-min(xs)+1, max(ys)-min(ys)+1))
        cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
        image = Image.new("RGB", (side*len(levels), side+64), "white")
        draw = ImageDraw.Draw(image)
        for panel, k in enumerate(levels):
            left = panel*side
            def project(cell):
                return (left + side/2 + (cell[0]-cx)*scale, 28+side/2 - (cell[1]-cy)*scale)

            draw.rectangle((left, 28, left+side-1, 28+side-1), fill="#b8bdc4")
            draw.text((left+8, 7), f"{'UAV' if k == level else 'Target'} slice   "
                      f"z(NED) {k*self.height_m:.1f} m   +X right, +Y up", fill="black")
            layer = evidence.get(k)
            if layer:
                for cell in layer.free_hits.keys() | layer.occupied_hits.keys():
                    if layer._occupied(cell):
                        color = "#22282e"
                    elif cell in layer.free_hits:
                        color = "#8fd5cf" if k == level and cell in distances else "#ffffff"
                    else:
                        continue
                    x, y = project(cell)
                    half = scale/2
                    draw.rectangle((x-half, y-half, x+half, y+half), fill=color)
                for cell in layer.visited:
                    x, y = project(cell)
                    draw.ellipse((x-2,y-2,x+2,y+2),fill="#8963ad")
            for marker in markers:
                if marker["level"] != k:
                    continue
                x, y = project(marker["cell"])
                target = not marker["symbol"].startswith("R")
                if target:
                    draw.ellipse((x-4,y-4,x+4,y+4), fill="#cd3135")
                else:
                    draw.rectangle((x-3,y-3,x+3,y+3), fill="#1c5491")
                draw.text((x+4,y-13 if target else y+2),marker["symbol"],fill="black",
                          stroke_width=1,stroke_fill="white")
            x, y = project(start)
            if k == level:
                draw.ellipse((x-4,y-4,x+4,y+4), fill="#f29d1e", outline="black")
                if self.yaw is not None:
                    draw.line((x,y,x+13*math.cos(self.yaw),y-13*math.sin(self.yaw)), fill="black", width=2)
            draw.text((left+6, side+36), "Grey unknown   White free   Black occupied   Teal connected", fill="black")
            draw.text((left+6, side+49), "Violet visited   Orange UAV   Red object   Blue viewpoint", fill="black")
        buffer = BytesIO()
        image.save(buffer, format="PNG")
        data = buffer.getvalue()
        table = dict(cell_m=geometry.resolution_m, slice_height_m=self.height_m,
                     ned_z_m=[k*self.height_m for k in levels], markers=markers,
                     allowed_target_ids=[o["id"] for o in allowed_targets],
                     allowed_region_ids=[o["id"] for o in allowed_regions])
        digest = hashlib.sha256(data).hexdigest()
        metadata = json.dumps(table, ensure_ascii=False, indent=2)
        stem = f"{view.map_step}-{digest[:12]}-{hashlib.sha256(metadata.encode()).hexdigest()[:8]}"
        self.directory.mkdir(parents=True, exist_ok=True)
        image_path = self.directory / (stem+".png")
        image_path.write_bytes(data)
        image_path.with_suffix(".json").write_text(metadata)
        audit = dict(image=image_path.name, sha256=digest, levels=levels, marker_count=len(markers))
        return dict(encoding="base64", mime_type="image/png", data=base64.b64encode(data).decode()), table, audit
