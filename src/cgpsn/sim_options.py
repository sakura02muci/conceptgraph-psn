"""Shared CLI options for single episodes and batch evaluations."""

from __future__ import annotations

from argparse import ArgumentParser
from pathlib import Path

from .skills import DEFAULT_COLLISION_PENALTY


def add_simulation_options(parser: ArgumentParser) -> None:
    parser.add_argument("--server-port", type=int, default=35000)
    parser.add_argument("--gpu-id", type=int, default=0)
    parser.add_argument("--sim-connect-timeout", type=int, default=120,
                        help="maximum seconds to wait for UE/ProjectAirSim connection")
    parser.add_argument("--reuse-existing-scenes", action="store_true",
                        help="ask the scene server to reuse a matching live UE scene")
    parser.add_argument("--max-decisions", type=int, default=100,
                        help="maximum skill replanning decisions; action budget remains the hard simulator cap")
    parser.add_argument("--collision-penalty", type=float, default=DEFAULT_COLLISION_PENALTY,
                        help="reward cost for a collision, from 0 to 1 (default: 0.1)")
    parser.add_argument(
        "--disable-online-reward-feedback", action="store_true",
        help="ablation: log computed rewards but send zero numeric rewards to the planner and skill feedback",
    )
    parser.add_argument("--confirm-max-forward-step", type=float, default=1.0,
                        help="maximum forward step while confirming a target")
    parser.add_argument("--weak-confirm-max-forward-step", type=float, default=0.5,
                        help="step cap for a single-view, low-confidence target candidate")
    parser.add_argument("--explore-clearance-reserve", type=float, default=1.25,
                        help="minimum front-depth clearance retained during exploration")
    parser.add_argument("--confirm-clearance-reserve", type=float, default=0.75,
                        help="minimum front-depth clearance retained during target confirmation")
    parser.add_argument("--vertical-clearance-reserve", type=float, default=1.75,
                        help="minimum depth clearance retained during vertical repositioning")
    parser.add_argument("--vertical-max-step", type=float, default=0.25,
                        help="maximum single vertical reposition step")
    parser.add_argument("--max-exploration-distance", type=float, default=15.0,
                        help="maximum map-node/region distance eligible for planning")
    parser.add_argument("--min-confirm-observations", type=int, default=2,
                        help="minimum independent map observations before confirming a target")
    parser.add_argument("--single-view-confirm-confidence", type=float, default=0.50,
                        help="confidence allowing a single-view target confirmation")
    parser.add_argument("--local-map-resolution", type=float, default=0.5,
                        help="world resolution for the depth-fused local free-space map")
    parser.add_argument("--local-map-max-range", type=float, default=15.0,
                        help="maximum depth range integrated into the local free-space map")
    parser.add_argument("--local-map-body-radius", type=float, default=0.50,
                        help="inflated horizontal body radius used for local traversability")
    parser.add_argument("--sweep-body-radius", type=float, default=0.65,
                        help="collision sweep radius; kept independent from route-map inflation")
    parser.add_argument("--horizontal-body-half-height", type=float, default=.45,
                        help="vertical half-height including margin for horizontal depth/map checks")
    parser.add_argument("--local-map-max-snap", type=float, default=2.5,
                        help="maximum distance to snap a semantic waypoint to free space")
    parser.add_argument("--local-map-max-path", type=float, default=16.0,
                        help="maximum connected local-map path length for a waypoint")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--use-target-image", action="store_true",
                        help="provide the public target reference image (also ranks detector crops in legacy mode)")
    parser.add_argument("--llm-visual-grounding", action="store_true",
                        help="use LLM target boxes and direction selection, without GroundingDINO or CLIP")
    parser.add_argument("--adaptive-grounding-down", action="store_true",
                        help="include down in visual grounding only when the horizontal views need help")
    parser.add_argument("--target-reacquisition", action="store_true",
                        help="briefly seek a lost visual match using its last measured position")
    parser.add_argument("--target-altitude-approach", action="store_true",
                        help="approach a consistently localized visual match with depth-checked vertical steps")
    parser.add_argument("--capture-grounding-views", type=int, default=0,
                        help="save this many initial grounding requests per episode for paired replay")
    parser.add_argument("--target-image-root", type=Path,
                        default=Path.home() / "graphwm_assets" / "target_crops",
                        help="root containing <map>/traj/annotations/images/object_*.png")
    parser.add_argument("--target-clip-root", type=Path,
                        default=Path.home() / "graphwm_assets" / "clip",
                        help="local OpenAI CLIP checkpoint directory")
    parser.add_argument(
        "--multiview-observation", action="store_true",
        help="request Front/Left/Right/Down cameras for local free-space mapping",
    )
    parser.add_argument(
        "--multiview-detection", action="store_true",
        help="diagnostic: run GroundingDINO on Front/Left/Right cameras",
    )
    parser.add_argument(
        "--max-reobservations", type=int, default=2,
        help="maximum bounded map-refresh scans when no executable options remain",
    )
    parser.add_argument(
        "--disable-horizontal-depth-gate", action="store_true",
        help="diagnostic only: bypass forward depth-clearance gating",
    )
    parser.add_argument(
        "--disable-sweep-guard", action="store_true",
        help="diagnostic only: bypass the local full-body sweep check for horizontal motion",
    )
    parser.add_argument("--active-stop", action="store_true",
                        help="require visual confirmation and observed proximity before issuing Stop")
    parser.add_argument("--vertical-search-skill", action="store_true",
                        help="try a measured vertical view when horizontal search or confirmation stalls")
    parser.add_argument("--progress-recovery-skill", action="store_true",
                        help="release stalled goals and measure progress after replanning")
    parser.add_argument("--up-camera", action="store_true",
                        help="request a real fifth UpCamera configured by the scene runner")
    parser.add_argument("--first-step-skills", action="store_true",
                        help="rank locally executable directions and confirm from distinct observations")
    parser.add_argument("--first-step-max-m", type=float, default=.25,
                        help="horizontal step cap for first-step navigation; steps >=0.5 m require observed free sweep")
    parser.add_argument("--adaptive-bootstrap-scan", action="store_true",
                        help="check for a measured first step before each initial turn; take at most two")
    parser.add_argument("--bounded-unknown-probes", action="store_true",
                        help="allow fresh-depth-checked 0.25 m horizontal probes when the local map is unknown")
    parser.add_argument("--layered-grid", action="store_true", help="attach height-layered occupancy to graph inspections")
    parser.add_argument("--egocentric-graph", action="store_true",
                        help="express inspected graph objects and waypoints relative to the UAV heading")
    parser.add_argument(
        "--no-graph-memory", action="store_true",
        help="ablation: rebuild semantic candidates from the current observation and disable global-graph inspection",
    )


def validate_llm_visual_grounding(parser, args):
    if args.first_step_max_m != .25 and not (
            .5 <= args.first_step_max_m <= 1. and args.first_step_skills
            and not args.disable_horizontal_depth_gate and not args.disable_sweep_guard):
        parser.error("--first-step-max-m must be 0.25 or in [0.5, 1] with first-step skills and both horizontal guards")
    if args.target_altitude_approach and not (args.llm_visual_grounding and args.vertical_search_skill):
        parser.error("--target-altitude-approach requires --llm-visual-grounding and --vertical-search-skill")
    if not 0 <= args.capture_grounding_views <= 20 or (args.capture_grounding_views and not args.llm_visual_grounding):
        parser.error("--capture-grounding-views takes 0–20 and requires LLM visual grounding when enabled")
    if not args.llm_visual_grounding:
        if args.adaptive_grounding_down or args.target_reacquisition:
            parser.error("adaptive down and target reacquisition require --llm-visual-grounding")
        return
    if not (args.first_step_skills and args.multiview_observation and args.active_stop):
        parser.error("--llm-visual-grounding requires --first-step-skills, --multiview-observation and --active-stop")
    if args.multiview_detection or args.disable_horizontal_depth_gate or args.disable_sweep_guard:
        parser.error("--llm-visual-grounding disables detector views and requires both horizontal safety checks")
