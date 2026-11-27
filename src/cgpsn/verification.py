"""Task-level visual verification, separate from detection and localization."""

from __future__ import annotations

import json
from typing import Any, Callable, Mapping


class VisualTargetVerifier:
    def __init__(self, request: Callable[[Mapping[str, Any]], str]):
        self.request = request

    def verify(self, task: str, target_id: str, evidence: Mapping[str, Any] | None) -> dict:
        if not evidence or not evidence.get("image"):
            return {"target_id": target_id, "verdict": "uncertain",
                    "reason": "no fresh crop for this observed node", "requests": 0}
        if evidence.get("age_actions", 0) > 8:
            return {"target_id": target_id, "verdict": "uncertain",
                    "reason": "crop exceeded the recent evidence window", "requests": 0}
        payload = {
            "kind": "conceptgraph_target_verification", "task": task,
            "target_id": target_id, "evidence": dict(evidence),
            "policy": (
                "Verify whether this specific observed object matches the task description. "
                "Check visible appearance, attributes and relations; a matching category or "
                "repeated detection alone is insufficient. Use uncertain if the image does "
                "not show enough detail or context. If target_reference_image is present, "
                "compare appearance against it, but do not infer location from the reference. "
                "Return JSON only: "
                '{"target_id":"...","verdict":"matches|mismatch|uncertain","reason":"..."}.'
            ),
        }
        if "age_actions" in evidence:
            payload["policy"] += (
                " The crop may be a recent historical view: use its age and recorded observation pose. "
                "Inspect context_image for relations. Confirm appearance only; do not infer environment "
                "task success or unique identity among identical props from a generic category match."
            )
        for attempt in range(1, 4):
            raw = self.request(payload)
            try:
                result = json.loads(raw)
                if (not isinstance(result, dict) or result.get("target_id") != target_id
                        or result.get("verdict") not in {"matches", "mismatch", "uncertain"}):
                    raise ValueError("verification must name the supplied target and a valid verdict")
                return {"target_id": target_id, "verdict": result["verdict"],
                        "reason": str(result.get("reason", ""))[:500], "requests": attempt,
                        "request": dict(getattr(self.request, "last_diagnostics", {}) or {})}
            except (ValueError, TypeError) as exc:
                payload["previous_validation_error"] = str(exc)
        # Invalid model output is not evidence against the object.
        return {"target_id": target_id, "verdict": "uncertain",
                "reason": "verification validation exhausted", "requests": 3}
