"""Final horizontal-action gate shared by navigation and simulator regressions."""

import math


HORIZONTAL_OFFSETS = {"forward": 0., "backward": math.pi, "back": math.pi,
                      "left": -math.pi / 2., "right": math.pi / 2.}


def assess_horizontal_action(local_space, position, yaw, action, step_m, clearance_m):
    if action not in HORIZONTAL_OFFSETS:
        return None
    if step_m is None or not math.isfinite(float(step_m)) or float(step_m) <= 0:
        return {"status": "unknown", "reason": "missing_explicit_translation_distance"}
    return local_space.assess_forward_sweep(
        position, yaw + HORIZONTAL_OFFSETS[action], float(step_m), clearance_m,
    )
