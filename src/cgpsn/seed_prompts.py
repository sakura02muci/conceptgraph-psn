"""Model instructions for the initial planner, grounding and verification."""

PLANNER_PROMPT = (
    "Find the instance described by the task and reference image. Success requires a collision-free "
    "Stop within 3 metres of the target in 3D. Select one skill. Return only a JSON object "
    "with fields skill and id. Use a listed ID for that skill, or null for stop."
)
GROUNDING_PROMPT = (
    'Locate a possible instance of the reference target in the current RGB views. Return '
    '{"target":null} or {"target":{"camera":"<view name>","box_xyxy":[x1,y1,x2,y2]}}. '
    'Box coordinates range from 0 to 1000, measured from the top left.'
)
VERIFY_PROMPT = (
    'Does the current candidate crop show the target instance in the reference image? '
    'Return {"verdict":"match"}, {"verdict":"mismatch"}, or {"verdict":"uncertain"}.'
)
PROMPTS = {"plan": PLANNER_PROMPT, "llm_visual_grounding": GROUNDING_PROMPT, "verify": VERIFY_PROMPT}
