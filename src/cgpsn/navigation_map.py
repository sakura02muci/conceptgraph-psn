"""Render a compact top-down navigation view for multimodal planning."""

from __future__ import annotations

import base64
from io import BytesIO
import math
from typing import Any, Mapping

from PIL import Image, ImageDraw, ImageFont


def _font(size: int) -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("DejaVuSans.ttf", size)
    except OSError:
        return ImageFont.load_default()


def _node_distance(node: Mapping[str, Any], pose: Any) -> float:
    point = node.get("centroid")
    if not isinstance(point, (list, tuple)) or len(point) < 2:
        return float("inf")
    return math.hypot(float(point[0]) - float(pose[0]), float(point[1]) - float(pose[1]))


def _points(view: Any, nodes: list[Mapping[str, Any]]) -> list[tuple[float, float]]:
    points = [tuple(float(v) for v in view.pose[:2])]
    for node in nodes:
        if isinstance(node.get("centroid"), (list, tuple)) and len(node["centroid"]) >= 2:
            points.append((float(node["centroid"][0]), float(node["centroid"][1])))
    for region in view.regions:
        for key in ("waypoint", "center"):
            point = region.get(key)
            if isinstance(point, (list, tuple)) and len(point) >= 2:
                points.append((float(point[0]), float(point[1])))
    return points


def _projector(view: Any, size: int, nodes: list[Mapping[str, Any]], margin: int = 58):
    points = _points(view, nodes)
    xs, ys = zip(*points) if points else ((0.0,), (0.0,))
    lo_x, hi_x = min(xs), max(xs)
    lo_y, hi_y = min(ys), max(ys)
    span = max(8.0, hi_x - lo_x, hi_y - lo_y)
    cx, cy = (lo_x + hi_x) / 2.0, (lo_y + hi_y) / 2.0
    lo_x, hi_x = cx - span / 2.0 - 1.0, cx + span / 2.0 + 1.0
    lo_y, hi_y = cy - span / 2.0 - 1.0, cy + span / 2.0 + 1.0
    usable = max(1, size - 2 * margin)

    def project(point: Any) -> tuple[int, int]:
        x, y = float(point[0]), float(point[1])
        px = margin + (x - lo_x) / max(1e-6, hi_x - lo_x) * usable
        py = size - margin - (y - lo_y) / max(1e-6, hi_y - lo_y) * usable
        return round(px), round(py)

    return project, (lo_x, hi_x, lo_y, hi_y)


def render_navigation_map(view: Any, *, size: int = 384, max_nodes: int = 40,
                          max_edges: int = 48) -> dict[str, str]:
    """Return a base64 JPEG image suitable for an OpenAI-compatible request.

    The map is deliberately symbolic: the LLM receives exact coordinates and
    candidate IDs in the compact JSON alongside this image. The drawing adds
    global spatial context without asking the model to infer safety-critical
    values from pixels.
    """
    target_ids = {str(item.get("node_id")) for item in view.target_candidates}
    target_nodes = [node for node in view.nodes if str(node.get("node_id")) in target_ids]
    other_nodes = [node for node in view.nodes if str(node.get("node_id")) not in target_ids]
    other_nodes.sort(key=lambda node: _node_distance(node, view.pose))
    nodes = target_nodes + other_nodes[:max(0, max_nodes - len(target_nodes))]
    image = Image.new("RGB", (size, size), (247, 249, 247))
    draw = ImageDraw.Draw(image)
    title_font, label_font, small_font = _font(17), _font(12), _font(10)
    project, bounds = _projector(view, size, nodes)
    lo_x, hi_x, lo_y, hi_y = bounds

    # Light metric grid makes the image spatially legible while leaving room
    # for labels. Grid coordinates are world metres, with Y increasing up.
    span = max(hi_x - lo_x, hi_y - lo_y)
    step = 1.0 if span <= 14 else 5.0
    gx = math.ceil(lo_x / step) * step
    while gx <= hi_x:
        x0, _ = project((gx, lo_y)); x1, _ = project((gx, hi_y))
        draw.line((x0, 50, x1, size - 48), fill=(224, 230, 224), width=1)
        gx += step
    gy = math.ceil(lo_y / step) * step
    while gy <= hi_y:
        _, y0 = project((lo_x, gy)); _, y1 = project((hi_x, gy))
        draw.line((48, y0, size - 48, y1), fill=(224, 230, 224), width=1)
        gy += step

    draw.text((18, 15), "UAV navigation graph (top-down X/Y)", fill=(25, 35, 28), font=title_font)
    draw.text((18, size - 29), f"world X [{lo_x:.1f}, {hi_x:.1f}]  Y [{lo_y:.1f}, {hi_y:.1f}] m",
              fill=(75, 86, 76), font=small_font)

    node_positions = {
        str(node.get("node_id")): project(node["centroid"])
        for node in nodes
        if isinstance(node.get("centroid"), (list, tuple)) and len(node["centroid"]) >= 2
    }
    visible_ids = set(node_positions)
    edge_count = 0
    for edge in getattr(view, "edges", []):
        if (str(edge.get("source", "")) not in visible_ids
                or str(edge.get("target", "")) not in visible_ids):
            continue
        if edge_count >= max_edges:
            break
        start = node_positions.get(str(edge.get("source", "")))
        end = node_positions.get(str(edge.get("target", "")))
        if start and end:
            draw.line((*start, *end), fill=(180, 188, 180), width=1)
            edge_count += 1
    # Draw route-certified region choices first so nodes remain visible.
    pose_xy = project(view.pose)
    for region in view.regions:
        waypoint = region.get("waypoint")
        if not isinstance(waypoint, (list, tuple)) or len(waypoint) < 2:
            continue
        end = project(waypoint)
        kind = str(region.get("navigation_kind", "semantic_region"))
        color = (39, 145, 86) if "frontier" in kind or "unknown" in kind else (43, 104, 180)
        draw.line((*pose_xy, *end), fill=(*color, 150), width=2)
        radius = 8 if "frontier" in kind else 7
        if "frontier" in kind:
            draw.polygon([(end[0], end[1] - radius), (end[0] + radius, end[1]),
                          (end[0], end[1] + radius), (end[0] - radius, end[1])], fill=color)
        else:
            draw.ellipse((end[0] - radius, end[1] - radius, end[0] + radius, end[1] + radius), fill=color)
        label = str(region.get("region_id", "region"))
        draw.text((end[0] + 10, end[1] - 15), label, fill=(24, 67, 105) if "frontier" not in kind else (20, 100, 55), font=small_font)

    # Draw all semantic nodes, highlighting target candidates in red.
    for node in nodes:
        point = node.get("centroid")
        if not isinstance(point, (list, tuple)) or len(point) < 2:
            continue
        xy = project(point)
        node_id = str(node.get("node_id", ""))
        is_target = node_id in target_ids
        color = (211, 61, 61) if is_target else (105, 112, 112)
        radius = 7 if is_target else 4
        draw.ellipse((xy[0] - radius, xy[1] - radius, xy[0] + radius, xy[1] + radius), fill=color)
        if is_target:
            label = f"{node_id} {str(node.get('label', 'object'))[:12]}"
            draw.text((xy[0] + 9, xy[1] - 17), label, fill=(143, 34, 34), font=label_font)

    # UAV marker and orientation-independent location marker.
    draw.ellipse((pose_xy[0] - 9, pose_xy[1] - 9, pose_xy[0] + 9, pose_xy[1] + 9),
                 fill=(25, 31, 30), outline=(255, 255, 255), width=2)
    draw.text((pose_xy[0] + 12, pose_xy[1] - 18), "UAV", fill=(25, 31, 30), font=label_font)

    legend_y = size - 52
    legend = [("target candidate", (211, 61, 61)), ("semantic region", (43, 104, 180)),
              ("unknown frontier", (39, 145, 86)), ("observed object", (105, 112, 112))]
    x = 165
    for label, color in legend:
        draw.ellipse((x, legend_y, x + 8, legend_y + 8), fill=color)
        draw.text((x + 12, legend_y - 3), label, fill=(75, 86, 76), font=small_font)
        x += 112 if label != "unknown frontier" else 120

    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=82, optimize=True)
    return {"encoding": "base64", "mime_type": "image/jpeg",
            "data": base64.b64encode(buffer.getvalue()).decode("ascii")}
