"""Verify appearance from the live crop and collect a bounded second view."""

import math

from .first_step_navigation import _step_towards
from .llm_grounding import corroborates_stop
from .motion import turn_toward
from .target_views import segment_outside_target


SECOND_VIEW_ACTION_BUDGET = 8
REACQUISITION_TTL = 4
REACQUISITION_MAX_DISTANCE = 5.
REACQUISITION_MAX_ACTIONS = 2
REACQUISITION_EPISODE_LIMIT = 8


class LiveTargetConfirmation:
    def __init__(self, verifier, task, *, reacquisition=False):
        self.verifier = verifier
        self.task = task
        self.audit = []
        self.second_view_audit = []
        self.anchor = None
        self.attempted_views = []
        self.reacquisition = reacquisition
        self.reacquisition_audit = []
        self.last_match = None
        self.reacquisition_attempts = 0

    def verify(self, observation):
        crop = observation.get("llm_visual_crop")
        if crop is None:
            return None
        result = observation.get("llm_visual_verification")
        if result is None:
            evidence = {key: crop[key] for key in ("image", "context_image", "camera_id", "bbox_xyxy")}
            evidence["target_reference_image"] = observation.get("target_image_reference")
            result = self.verifier.verify(self.task, crop.get("node_id", "current_crop"), evidence)
            center = crop.get("measured_center")
            entry = {**result, "action_count": crop["step"], "camera": crop["camera_id"],
                     "bbox_xyxy": crop["bbox_xyxy"], "measured_center": center,
                     "distance_m": math.dist(observation["pose"], center) if center is not None else None}
            self.audit.append(entry)
            observation["llm_visual_verification"] = entry
            result = entry
        return result

    def update(self, observation, action_count):
        """Return the fresh match and whether it authorizes Stop."""
        result = self.verify(observation)
        anchor = self.anchor
        center = result.get("measured_center") if result else None
        verdict = result.get("verdict") if result else None
        if self.reacquisition:
            self._remember_match(result, action_count)
        near_match = verdict == "matches" and result["distance_m"] is not None and result["distance_m"] <= 3.
        if anchor is not None:
            elapsed = action_count - anchor["start"]
            same_location = center is not None and math.dist(anchor["center"], center) <= .75
            if result is not None:
                result["anchor_action"] = anchor["start"]
                result["anchor_relation"] = ("unlocalized" if center is None else
                                             "same_location" if same_location else "different_location")
            # Evaluate the frame produced by the eighth action, then release the anchor.
            if result is None:
                reason = "missing_crop"
            elif verdict != "matches":
                reason = verdict or "uncertain"
            elif center is None:
                reason = "missing_depth"
            elif not same_location:
                reason = "inconsistent_center"
            elif not near_match:
                reason = "outside_observed_radius"
            elif not corroborates_stop([(anchor["pose"], anchor["center"])], observation["pose"], center):
                reason = "insufficient_parallax"
            else:
                reason = "corroborated"
            self.second_view_audit.append({"event": "observation", "action_count": action_count,
                                           "anchor_action": anchor["start"], "reason": reason})
            if elapsed <= SECOND_VIEW_ACTION_BUDGET and reason == "corroborated":
                result["corroborated_distinct_view"] = True
                return result, True
            if same_location and verdict == "mismatch":
                self.release_anchor(observation["pose"], action_count, "same_location_mismatch")
            elif elapsed >= SECOND_VIEW_ACTION_BUDGET:
                self.release_anchor(observation["pose"], action_count, "second_view_budget")
        if self.anchor is None and near_match:
            previous = [attempt for attempt in self.attempted_views
                        if math.dist(center, attempt["center"]) <= .75]
            if previous and (len(previous) >= 2 or previous[0]["reason"] == "same_location_mismatch"
                             or math.dist(observation["pose"], previous[0]["pose"]) < .5):
                return result, False
            result["started_anchor"] = True
            self.anchor = {"pose": list(observation["pose"]), "center": list(center),
                           "start": action_count, "side": None, "recovery_actions": 0, "looked": False}
            self.second_view_audit.append({"event": "started", "action_count": action_count,
                                           "retry": bool(previous)})
        return result, False

    def release_anchor(self, pose, action_count, reason):
        anchor = self.anchor
        self.attempted_views.append({"center": anchor["center"], "pose": list(pose), "reason": reason})
        self.second_view_audit.append({"event": "released", "action_count": action_count,
                                       "anchor_action": anchor["start"], "reason": reason})
        self.anchor = None

    def second_view_step(self, checks, pose, yaw, clearance, result, action_count):
        anchor = self.anchor
        usable = (result and result.get("verdict") == "matches"
                  and result.get("anchor_relation") == "same_location" and result["distance_m"] <= 3.)
        if usable or action_count == anchor["start"]:
            action = self.viewpoint_step(checks, pose, clearance)
            if action:
                return action, "bounded_second_view"
        if anchor["recovery_actions"] >= REACQUISITION_MAX_ACTIONS:
            self.release_anchor(pose, action_count, "second_view_reacquisition_budget")
            return None, None
        center = anchor["center"]
        turn = None if anchor["looked"] else turn_toward(yaw, center[0] - pose[0], center[1] - pose[1])
        if turn:
            action = (turn[0], min(turn[1], 45.))
            anchor["looked"] = True
        else:
            action = self.viewpoint_step(checks, pose, clearance, allow_other_side=True)
        if action is None:
            self.release_anchor(pose, action_count, "no_safe_second_view")
            return None, None
        anchor["recovery_actions"] += 1
        self.second_view_audit.append({"event": "reacquisition", "action_count": action_count,
                                       "anchor_action": anchor["start"], "action": action[0]})
        return action, "bounded_second_view_reacquisition"

    def _remember_match(self, result, action_count):
        previous = self.last_match
        verdict = result.get("verdict") if result else None
        distance = result.get("distance_m") if result else None
        if verdict == "matches" and distance is not None and distance <= REACQUISITION_MAX_DISTANCE:
            if previous and previous["attempts"]:
                delta = math.dist(previous["center"], result["measured_center"])
                self.reacquisition_audit.append({"action_count": action_count, "event": "fresh_match",
                                                 "center_delta_m": delta, "same_location": delta <= .75})
            self.last_match = {"center": list(result["measured_center"]), "action_count": action_count,
                               "attempts": 0, "looked": False, "checked_action": None}
        elif previous:
            reason = None
            if verdict == "mismatch":
                reason = "mismatch"
            elif verdict == "matches" and distance is not None:
                reason = "distant_match"
            elif action_count - previous["action_count"] > REACQUISITION_TTL:
                reason = "expired"
            if reason:
                self.release_match(action_count, reason)

    def release_match(self, action_count, reason):
        if self.last_match is not None:
            self.reacquisition_audit.append({"action_count": action_count, "event": "released", "reason": reason})
            self.last_match = None

    def reacquisition_step(self, checks, pose, yaw, action_count, clearance):
        """Use a previous match as a motion hint; only update() can authorize Stop."""
        hint = self.last_match
        if (hint is None or self.reacquisition_attempts >= REACQUISITION_EPISODE_LIMIT
                or not 0 < action_count - hint["action_count"] <= REACQUISITION_TTL
                or hint["attempts"] >= REACQUISITION_MAX_ACTIONS or hint["checked_action"] == action_count):
            return None
        hint["checked_action"] = action_count
        center = hint["center"]
        # Look without advancing when close. A verified anchor owns near-target parallax.
        dx, dy = center[0] - pose[0], center[1] - pose[1]
        turn = None if hint["looked"] or math.hypot(dx, dy) < .25 else turn_toward(yaw, dx, dy)
        if turn is not None and turn[1] >= 15.:
            action = turn[0], min(turn[1], 45.)
            hint["looked"] = True
        else:
            step = _step_towards(checks, pose, center, max(1., clearance)) if math.dist(pose, center) > 3. else None
            if step is None:
                self.release_match(action_count, "no_useful_checked_action")
                return None
            action = step["action"], step["step_m"]
        hint["attempts"] += 1
        self.reacquisition_attempts += 1
        record = {"action_count": action_count, "event": "attempt", "reference_action": hint["action_count"],
                  "center": center, "action": action[0], "value": action[1], "executed": False}
        self.reacquisition_audit.append(record)
        return action, record

    def viewpoint_step(self, checks, pose, clearance, *, allow_other_side=False):
        """Choose a checked short lateral step around the first observation's anchor."""
        anchor = self.anchor
        if anchor is None:
            return None
        center = anchor["center"]
        def bearing(p):
            return math.atan2(p[1] - center[1], p[0] - center[0])
        choices = []
        for check in checks:
            step = min(check["step_m"], .25)
            if step <= .10:
                continue
            heading = check["heading"]
            end = [pose[0] + step * math.cos(heading), pose[1] + step * math.sin(heading), pose[2]]
            if math.dist(end, center) > 3. or not segment_outside_target(pose, end, center, clearance):
                continue
            delta = math.remainder(bearing(end) - bearing(pose), 2 * math.pi)
            side = 1 if delta > 0 else -1
            if abs(delta) >= math.radians(1) and (allow_other_side or anchor["side"] in (None, side)):
                angle = abs(math.remainder(bearing(end) - bearing(anchor["pose"]), 2 * math.pi))
                choices.append((min(angle, math.radians(15.)), -math.dist(end, center),
                                side, check["action"], step))
        if not choices:
            return None
        _, _, anchor["side"], action, step = max(choices)
        return action, step
