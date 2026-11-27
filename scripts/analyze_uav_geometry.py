#!/usr/bin/env python3
"""Extract the collision-envelope evidence available in an AerialDojo config.

The AerialDojo robot config names Unreal meshes but does not store their bounds.
This report therefore separates facts from the config (enabled links and joint
origins) from the conservative radius used by the local planner.  A mesh-bounds
JSON can be supplied later when the Unreal asset is decoded.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping


DEFAULT_CONFIG = Path(
    "/DATA/DATANAS1/AerialDojo/AerialDojo/config/sim_config/collision.jsonc"
)


def _strip_jsonc_comments(text: str) -> str:
    """Remove // comments without modifying quoted strings."""
    result: list[str] = []
    in_string = False
    escaped = False
    index = 0
    while index < len(text):
        char = text[index]
        if in_string:
            result.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            index += 1
            continue
        if char == '"':
            in_string = True
            result.append(char)
            index += 1
            continue
        if char == "/" and index + 1 < len(text) and text[index + 1] == "/":
            newline = text.find("\n", index + 2)
            if newline < 0:
                break
            result.append("\n")
            index = newline + 1
            continue
        result.append(char)
        index += 1
    return "".join(result)


def load_jsonc(path: Path) -> dict[str, Any]:
    return json.loads(_strip_jsonc_comments(path.read_text(encoding="utf-8")))


def _xyz(origin: Mapping[str, Any]) -> tuple[float, float, float]:
    value = origin.get("xyz", [0.0, 0.0, 0.0])
    if isinstance(value, str):
        values = value.split()
    else:
        values = value
    if len(values) < 3:
        raise ValueError("origin.xyz must contain three values")
    return tuple(float(values[index]) for index in range(3))


def _bounds_for_asset(mesh_bounds: Mapping[str, Any] | None, asset: str) -> tuple[list[float], list[float]] | None:
    if not mesh_bounds:
        return None
    raw = mesh_bounds.get(asset)
    if not isinstance(raw, Mapping):
        return None
    minimum = raw.get("min") or raw.get("bbox_min")
    maximum = raw.get("max") or raw.get("bbox_max")
    if not isinstance(minimum, (list, tuple)) or not isinstance(maximum, (list, tuple)):
        return None
    if len(minimum) < 3 or len(maximum) < 3:
        return None
    return ([float(value) for value in minimum[:3]], [float(value) for value in maximum[:3]])


def analyze_config(
    config: Mapping[str, Any], *, configured_guard_radius_m: float = 0.65,
    mesh_bounds: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    links = config.get("links", [])
    if not isinstance(links, list):
        raise ValueError("config.links must be a list")
    link_rows: list[dict[str, Any]] = []
    visual_assets: list[str] = []
    for link in links:
        if not isinstance(link, Mapping):
            continue
        name = str(link.get("name", ""))
        collision = bool((link.get("collision") or {}).get("enabled", False))
        geometry = (link.get("visual") or {}).get("geometry") or {}
        asset = str(geometry.get("name", ""))
        row = {"name": name, "collision_enabled": collision, "visual_asset": asset}
        if asset:
            visual_assets.append(asset)
        link_rows.append(row)

    joints = config.get("joints", [])
    attachment_rows: list[dict[str, Any]] = []
    for joint in joints if isinstance(joints, list) else []:
        if not isinstance(joint, Mapping):
            continue
        xyz = _xyz(joint.get("origin") or {})
        attachment_rows.append({
            "id": str(joint.get("id", "")),
            "parent_link": str(joint.get("parent-link", "")),
            "child_link": str(joint.get("child-link", "")),
            "xyz_m": [round(value, 6) for value in xyz],
            "horizontal_radius_m": round(math.hypot(xyz[0], xyz[1]), 6),
        })

    attachment_radius = max(
        (row["horizontal_radius_m"] for row in attachment_rows), default=0.0
    )
    attachment_vertical = max(
        (abs(row["xyz_m"][2]) for row in attachment_rows), default=0.0
    )
    mesh_rows: list[dict[str, Any]] = []
    mesh_radius = None
    mesh_vertical = None
    for link in link_rows:
        if not link["collision_enabled"]:
            continue
        bounds = _bounds_for_asset(mesh_bounds, link["visual_asset"])
        if bounds is None:
            continue
        minimum, maximum = bounds
        half = [(maximum[index] - minimum[index]) / 2.0 for index in range(3)]
        center = [(maximum[index] + minimum[index]) / 2.0 for index in range(3)]
        radius = math.hypot(half[0], half[1]) + math.hypot(center[0], center[1])
        mesh_radius = max(mesh_radius or 0.0, radius)
        mesh_vertical = max(mesh_vertical or 0.0, abs(center[2]) + half[2])
        mesh_rows.append({
            "link": link["name"], "asset": link["visual_asset"],
            "min_m": minimum, "max_m": maximum,
            "center_m": center, "half_extent_m": half,
            "horizontal_radius_m": radius,
        })

    conservative_radius = max(float(configured_guard_radius_m), mesh_radius or 0.0)
    return {
        "physics_type": config.get("physics-type"),
        "active_collision_links": [row["name"] for row in link_rows if row["collision_enabled"]],
        "visual_assets_on_collision_enabled_links": sorted({
            row["visual_asset"] for row in link_rows
            if row["collision_enabled"] and row["visual_asset"]
        }),
        "visual_assets": sorted(set(visual_assets)),
        "links": link_rows,
        "attachments": attachment_rows,
        "attachment_envelope": {
            "horizontal_radius_m": round(attachment_radius, 6),
            "vertical_extent_m": round(attachment_vertical, 6),
            "collision_enabled": False,
        },
        "visual_mesh_bounds": mesh_rows,
        "visual_mesh_bounds_available": bool(mesh_rows),
        "visual_mesh_envelope": {
            "horizontal_radius_m": None if mesh_radius is None else round(mesh_radius, 6),
            "vertical_extent_m": None if mesh_vertical is None else round(mesh_vertical, 6),
        },
        "planner_guard": {
            "configured_radius_m": round(float(configured_guard_radius_m), 6),
            "recommended_horizontal_radius_m": round(conservative_radius, 6),
            "shape": "horizontal_circle_about_root",
            "status": "conservative_until_unreal_mesh_bounds_are_available",
        },
        "limitations": [
            "The config enables collision only on Frame; Prop_* links have no collision.enabled=true.",
            "The Quadrotor1 Unreal mesh bounds are not stored in collision.jsonc.",
            "Even extracted visual mesh bounds may differ from the Unreal collision hull.",
            "A horizontal radius does not cover vertical body extent or overhanging geometry.",
        ],
    }


def build_report(config_path: Path, *, configured_guard_radius_m: float = 0.65,
                 mesh_bounds_path: Path | None = None) -> dict[str, Any]:
    config = load_jsonc(config_path)
    mesh_bounds = None
    if mesh_bounds_path is not None:
        mesh_bounds = json.loads(mesh_bounds_path.read_text(encoding="utf-8"))
    report = analyze_config(
        config, configured_guard_radius_m=configured_guard_radius_m,
        mesh_bounds=mesh_bounds,
    )
    report["config_path"] = str(config_path)
    report["config_sha256"] = hashlib.sha256(config_path.read_bytes()).hexdigest()
    report["mesh_bounds_path"] = str(mesh_bounds_path) if mesh_bounds_path else None
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--configured-guard-radius", type=float, default=0.65)
    parser.add_argument("--mesh-bounds", type=Path,
                        help="optional JSON mapping Unreal asset names to min/max bounds")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.configured_guard_radius <= 0:
        parser.error("--configured-guard-radius must be positive")
    report = build_report(
        args.config, configured_guard_radius_m=args.configured_guard_radius,
        mesh_bounds_path=args.mesh_bounds,
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.output:
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
