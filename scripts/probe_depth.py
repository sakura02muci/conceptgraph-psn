#!/usr/bin/env python3
"""Capture aligned RGB-D at several headings, without calling a language model."""

from __future__ import annotations

import argparse
import io
import json
import os
from pathlib import Path
import sys

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from cgpsn.task_io import load_task_file


def depth_statistics(depth: np.ndarray) -> dict:
    """Keep raw transport ranges as well as the gate's valid-pixel statistics."""
    depth = np.asarray(depth, dtype=np.float32)
    if depth.ndim == 3:
        depth = depth[..., 0]
    h, w = depth.shape
    regions = {"full": depth,
               "gate_center": depth[int(.15*h):int(.85*h), int(.25*w):int(.75*w)]}
    result = {"shape": list(depth.shape)}
    for name, array in regions.items():
        finite = array[np.isfinite(array)]
        valid = array[np.isfinite(array) & (array > .05) & (array < 100)]
        stats = {"finite_fraction": float(finite.size / array.size),
                 "valid_fraction": float(valid.size / array.size),
                 "at_or_above_100m_fraction": float(np.mean(array >= 100)),
                 "raw_min": float(finite.min()) if finite.size else None,
                 "raw_max": float(finite.max()) if finite.size else None}
        stats["percentiles_m"] = (
            dict(zip(["p02", "p05", "p50", "p95", "p98"],
                     map(float, np.percentile(valid, [2, 5, 50, 95, 98]))))
            if valid.size else {})
        if name == "gate_center":
            clearance = float(np.percentile(valid, 5)) if valid.size >= 64 else None
            stats["clearance_m"] = clearance
            stats["allows_1m_step_plus_1m_reserve"] = clearance is not None and clearance >= 2
        result[name] = stats
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-file", type=Path, required=True)
    parser.add_argument("--task-id", required=True)
    parser.add_argument("--server-port", type=int, default=35004)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--headings", type=int, default=4, choices=range(1, 5))
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rows = [r for r in load_task_file(args.task_file)
            if str(r.get("episode_id", r.get("task_id"))) == args.task_id]
    if len(rows) != 1:
        parser.error("task-id must identify exactly one task")
    source = Path(os.environ.get("CGPSN_AERIALDOJO_SOURCE",
                                "/DATA/DATANAS1/AerialDojo/AerialDojo"))
    sys.path.insert(0, str(source))
    from AerialDojo.env_uav import SimpleUAVEnv, UAVEnvConfig

    args.output_dir.mkdir(parents=True, exist_ok=True)
    env = SimpleUAVEnv(tasks=rows, config=UAVEnvConfig(
        server_host="127.0.0.1", server_port=args.server_port, gpu_id=args.gpu_id,
        connect_timeout=120, batch_size=1, max_steps=args.headings+2,
        cameras=("0", "1", "2", "3"), motion_mode="teleport", rgb_mode="png",
        depth_mode="float32_m", scene_config_name="scene_collision.jsonc",
        terminate_on_success=False, teleport_settle_seconds=.15,
    ))
    report = {"task_id": args.task_id, "map_name": rows[0].get("map_name"),
              "server_port": args.server_port, "frames": []}
    try:
        raw = env.reset(batch=rows)[0]
        for heading in range(args.headings):
            frame = {"heading_index": heading, "yaw_offset_degrees": heading*90,
                     "state": raw.get("state"), "cameras": {}}
            for index, value in enumerate(raw.get("depth") or []):
                depth = np.asarray(value, dtype=np.float32)
                name = ["front", "left", "right", "down"][index]
                stem = args.output_dir / f"heading_{heading}_{name}"
                np.save(str(stem)+"_depth.npy", depth)
                rgb = raw["rgb"][index]
                img = (Image.open(io.BytesIO(rgb)).convert("RGB")
                       if isinstance(rgb, (bytes, bytearray)) else Image.fromarray(rgb))
                img.save(str(stem)+"_rgb.png")
                frame["cameras"][name] = depth_statistics(depth)
            report["frames"].append(frame)
            (args.output_dir / "depth_report.json").write_text(
                json.dumps(report, ensure_ascii=False, indent=2)+"\n")
            print(json.dumps({"heading": heading, "front": frame["cameras"]["front"]}),
                  flush=True)
            if heading+1 < args.headings:
                observations, _, _, _ = env.step(["rotl"], step_sizes=[90.0], is_fixed=False)
                raw = observations[0]
    finally:
        env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
