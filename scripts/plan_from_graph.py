#!/usr/bin/env python3
"""Make one grounded skill decision from a ConceptGraph scene-graph JSON file."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from cgpsn import (ConceptGraphPSNAgent, GlobalMapMemory, HeuristicPlanner,
                   SceneGraphTargetPlanner, SkillLibrary)  # noqa: E402
from cgpsn.llm_client import OpenAICompatibleMapClient  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--graph", type=Path, required=True, help="ConceptGraph scene graph JSON")
    parser.add_argument("--pose", type=float, nargs=3, required=True, metavar=("X", "Y", "Z"))
    parser.add_argument("--task", required=True, help="natural-language target/task description")
    parser.add_argument("--state", type=Path, help="optional persistent map/skill state JSON")
    parser.add_argument("--llm", action="store_true", help="use OpenAI-compatible planner configured by CGPSN_LLM_*")
    parser.add_argument("--mark-scan-complete", action="store_true", help="record a successful initial scan before planning")
    parser.add_argument("--visited-region", action="append", default=[], help="record a completed region visit; may be repeated")
    args = parser.parse_args()

    memory_path = args.state.with_name(args.state.stem + ".map.json") if args.state else None
    skills_path = args.state.with_name(args.state.stem + ".skills.json") if args.state else None
    state = json.loads(args.state.read_text(encoding="utf-8")) if args.state and args.state.exists() else None
    memory = GlobalMapMemory.load(memory_path) if memory_path and memory_path.exists() else GlobalMapMemory()
    skills = SkillLibrary.load(skills_path) if skills_path and skills_path.exists() else SkillLibrary()
    if args.mark_scan_complete:
        memory.mark_scan_complete()
    for region_id in args.visited_region:
        memory.mark_region_visited(region_id)
    graph = json.loads(args.graph.read_text(encoding="utf-8"))
    planner = SceneGraphTargetPlanner(OpenAICompatibleMapClient.from_env()) if args.llm else HeuristicPlanner()
    agent = ConceptGraphPSNAgent(memory, skills, planner)
    if state and state.get("scan_complete"):
        memory.mark_scan_complete()
    decision, view = agent.decide(graph, args.pose, args.task)
    print(json.dumps({"decision": decision.to_dict(), "map": view.to_dict()}, ensure_ascii=False, indent=2))
    if args.state:
        memory.save(memory_path)
        skills.save(skills_path)
        args.state.parent.mkdir(parents=True, exist_ok=True)
        args.state.write_text(json.dumps({"scan_complete": memory.scan_complete}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
