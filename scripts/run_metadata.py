"""Hash the policy, scene and local perception assets used by an evaluation."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Iterable


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _digest_paths(paths: Iterable[Path]) -> str:
    digest = hashlib.sha256()
    for path in sorted({item.resolve() for item in paths}, key=str):
        if not path.is_file():
            raise FileNotFoundError(f"required evaluation asset is missing: {path}")
        digest.update(str(path).encode("utf-8"))
        digest.update(b"\0")
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        digest.update(b"\0")
    return digest.hexdigest()


def collect_run_provenance(
    root: Path, *, aerialdojo_root: Path | None = None, use_detector: bool = True,
) -> dict[str, str]:
    """Hash the controller, scene and assets required by the selected perception path."""
    root = root.resolve()
    conceptgraph_sources = sorted((root / "src" / "cgpsn").glob("*.py"))
    vendored_uav_sources = sorted((root / "src" / "conceptgraphs_uav").glob("*.py"))
    psn_sources = sorted((root / "src" / "psn_uav").glob("*.py"))
    runner_sources = [root / "scripts" / name for name in (
        "run_sim_smoke.py", "run_pilot_eval.py", "audit_pilot.py",
        "diagnose_bottlenecks.py", "run_metadata.py",
    )]
    gdino_root = root / "src"
    if aerialdojo_root is None:
        aerialdojo_root = Path(os.environ.get(
            "CGPSN_AERIALDOJO_SOURCE", "/DATA/DATANAS1/AerialDojo/AerialDojo"
        ))
    aerialdojo_root = aerialdojo_root.resolve()
    aerialdojo_sources = [
        aerialdojo_root / "AerialDojo" / "env_uav.py",
        aerialdojo_root / "AerialDojo" / "env_utils_uav.py",
        aerialdojo_root / "AerialDojo" / "projectairsim_plugin"
        / "ProjectAirSimSimulatorClientTool.py",
    ]
    source_files = [*conceptgraph_sources, *runner_sources, *vendored_uav_sources,
                    *psn_sources, *aerialdojo_sources]
    if use_detector:
        source_files.extend((gdino_root / "groundingdino").rglob("*.py"))
    scene_config = Path(os.environ.get(
        "CGPSN_SCENE_CONFIG",
        str(aerialdojo_root / "config" / "sim_config" / "scene_collision.jsonc"),
    )).expanduser()
    if not scene_config.is_file():
        raise FileNotFoundError("scene_collision.jsonc was not found in the local AerialDojo checkouts")
    provenance = {
        "controller_source_sha256": _digest_paths(source_files),
        "scene_config_path": str(scene_config.resolve()),
        "scene_config_sha256": sha256_file(scene_config),
    }
    if not use_detector:
        return {**provenance, "visual_grounding_backend": "llm"}

    detector_config = gdino_root / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py"
    detector_checkpoint = Path(os.environ.get(
        "CGPSN_GROUNDINGDINO_CHECKPOINT",
        str(root / "assets" / "groundingdino_swint_ogc.pth"),
    )).expanduser()
    hub_root = Path.home() / ".cache" / "huggingface" / "hub" / "models--bert-base-uncased" / "snapshots"
    snapshots = sorted(path for path in hub_root.iterdir() if path.is_dir()) if hub_root.is_dir() else []
    snapshot = next((path for path in reversed(snapshots)
                     if all((path / name).is_file() for name in (
                         "config.json", "model.safetensors", "tokenizer.json",
                         "tokenizer_config.json", "vocab.txt",
                     ))), None)
    if snapshot is None:
        raise FileNotFoundError(
        "local bert-base-uncased weights/tokenizer are missing; populate the Hugging Face cache "
            "before an offline evaluation"
        )

    return {
        **provenance,
        "detector_config_path": str(detector_config.resolve()),
        "detector_config_sha256": sha256_file(detector_config),
        "detector_checkpoint_path": str(detector_checkpoint.resolve()),
        "detector_checkpoint_sha256": sha256_file(detector_checkpoint),
        "tokenizer_snapshot": snapshot.name,
        "tokenizer_assets_sha256": _digest_paths(snapshot.iterdir()),
    }
