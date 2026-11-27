"""Save RGB-D and geometric evidence for reproducible collision diagnostics."""

import io
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from PIL import Image


def save_collision_snapshot(directory: Path, raw: Mapping[str, Any], *,
                            action: Mapping[str, Any], local_space: Any = None) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    for index, depth in enumerate(raw.get("depth") or []):
        np.save(directory / f"camera_{index}_depth.npy", np.asarray(depth, dtype=np.float32))
    for index, rgb in enumerate(raw.get("rgb") or []):
        image = (Image.open(io.BytesIO(rgb)).convert("RGB")
                 if isinstance(rgb, (bytes, bytearray)) else Image.fromarray(np.asarray(rgb)))
        image.save(directory / f"camera_{index}_rgb.png")
    metadata = {"state_before": raw.get("state"), "action": dict(action)}
    if "camera_offsets_body" in raw:
        from cgpsn.camera_rig import camera_offsets_body

        metadata["camera_offsets_body"] = camera_offsets_body(raw).tolist()
    if "up_camera_offset_m" in raw:
        metadata["up_camera_offset_m"] = float(raw["up_camera_offset_m"])
        metadata["camera_order"] = ["front", "left", "right", "down", "up"]
    if local_space is not None:
        metadata["local_map"] = {
            "resolution_m": local_space.resolution_m,
            "body_radius_m": local_space.body_radius_m,
            "body_half_height_m": local_space.body_half_height_m,
            "frames_integrated": local_space.frames_integrated,
            "flight_level_m": local_space.flight_level_m,
            "free": [{"cell": list(cell), "free_hits": hits}
                     for cell, hits in local_space.free_hits.items() if hits > 0],
            "occupied": [
                {"cell": list(cell), "occupied_hits": hits,
                 "free_hits": local_space.free_hits.get(cell, 0),
                 "recent_hits": local_space.recent_occupied_hits.get(cell, 0),
                 "blocks_sweep": local_space._occupied(cell)}
                for cell, hits in local_space.occupied_hits.items()
            ],
        }
    def encode(value):
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)
    (directory / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=encode) + "\n", encoding="utf-8")
    return str(directory.resolve())
